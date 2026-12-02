// BC1 and BC3 codec functions from Microsoft Xbox ATG FastBlockCompress.
// https://github.com/microsoft/Xbox-ATG-Samples/blob/main/XDKSamples/Graphics/FastBlockCompress/Shaders/BlockCompress.hlsli
//
// MIT License
//
// Copyright (c) Microsoft Corporation.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#language slang 2026
module BlockCompression;

namespace Metallic.BlockCompression
{
uint ColorTo565(float3 color)
{
    uint3 rgb = round(color * float3(31.0f, 63.0f, 31.0f));
    return (rgb.r << 11) | (rgb.g << 5) | rgb.b;
}

void GetMinMaxChannel(float block[16], out float minC, out float maxC)
{
    minC = block[0];
    maxC = block[0];

    for (int i = 1; i < 16; ++i)
    {
        minC = min(minC, block[i]);
        maxC = max(maxC, block[i]);
    }
}

void GetMinMaxRGB(float3 colorBlock[16], out float3 minColor, out float3 maxColor)
{
    minColor = colorBlock[0];
    maxColor = colorBlock[0];

    for (int i = 1; i < 16; ++i)
    {
        minColor = min(minColor, colorBlock[i]);
        maxColor = max(maxColor, colorBlock[i]);
    }
}

void InsetMinMaxRGB(inout float3 minColor, inout float3 maxColor, float colorScale)
{
    // Since we have four points, (1/16) * (max-min) will give us half the distance between
    //  two points on the line in color space
    float3 offset = (1.0f / 16.0f) * (maxColor - minColor);

    // After applying the offset, we want to round up or down to the next integral color value (0 to 255)
    colorScale *= 255.0f;
    maxColor = ceil((maxColor - offset) * colorScale) / colorScale;
    minColor = floor((minColor + offset) * colorScale) / colorScale;
}

uint GetIndicesRGB(float3 block[16], float3 minColor, float3 maxColor)
{
    uint indices = 0;

    // For each input color, we need to select between one of the following output colors:
    //  0: maxColor
    //  1: (2/3)*maxColor + (1/3)*minColor
    //  2: (1/3)*maxColor + (2/3)*minColor
    //  3: minColor
    //
    // We essentially just project (block[i] - maxColor) onto (minColor - maxColor), but we pull out
    //  a few constant terms.
    float3 diag = minColor - maxColor;
    float stepInc = 3.0f / dot(diag, diag); // Scale up by 3, because our indices are between 0 and 3
    diag *= stepInc;
    float c = stepInc * (dot(maxColor, maxColor) - dot(maxColor, minColor));

    for (int i = 15; i >= 0; --i)
    {
        // Compute the index for this block element
        uint index = round(dot(block[i], diag) + c);

        // Now we need to convert our index into the somewhat unintuivive BC1 indexing scheme:
        //  0: maxColor
        //  1: minColor
        //  2: (2/3)*maxColor + (1/3)*minColor
        //  3: (1/3)*maxColor + (2/3)*minColor
        //
        // The mapping is:
        //  0 -> 0
        //  1 -> 2
        //  2 -> 3
        //  3 -> 1
        //
        // We can perform this mapping using bitwise operations, which is faster
        //  than predication or branching as long as it doesn't increase our register
        //  count too much. The mapping in binary looks like:
        //  00 -> 00
        //  01 -> 10
        //  10 -> 11
        //  11 -> 01
        //
        // Splitting it up by bit, the output looks like:
        //  bit1_out = bit0_in XOR bit1_in
        //  bit0_out = bit1_in
        uint bit0_in = index & 1;
        uint bit1_in = index >> 1;
        indices |= ((bit0_in^bit1_in) << 1) | bit1_in;

        if (i != 0)
        {
            indices <<= 2;
        }
    }

    return indices;
}

void GetIndicesAlpha(float block[16], float minA, float maxA, inout uint2 _packed)
{
    float d = minA - maxA;
    float stepInc = 7.0f / d;

    // Both _packed.x and _packed.y contain index values, so we need two loops

    uint index = 0;
    uint _shift = 16;
    int i = 0;
    for (i = 0; i < 6; ++i)
    {
        // For each input alpha value, we need to select between one of eight output values
        //  0: maxA
        //  1: (6/7)*maxA + (1/7)*minA
        //  ...
        //  6: (1/7)*maxA + (6/3)*minA
        //  7: minA
        index = round(stepInc * (block[i] - maxA));

        // Now we need to convert our index into the BC indexing scheme:
        //  0: maxA
        //  1: minA
        //  2: (6/7)*maxA + (1/7)*minA
        //  ...
        //  7: (1/7)*maxA + (6/3)*minA
        index += (index > 0) - (7 * (index == 7));

        _packed.x |= (index << _shift);
        _shift += 3;
    }

    // The 6th index straddles the two uints
    _packed.y |= (index >> 1);

    _shift = 2;
    for (i = 6; i < 16; ++i)
    {
        index = round((block[i] - maxA) * stepInc);
        index += (index > 0) - (7 * (index == 7));

        _packed.y |= (index << _shift);
        _shift += 3;
    }
}

public uint2 CompressBC1Block(float3 block[16], float colorScale = 1.0f)
{
    float3 minColor, maxColor;
    GetMinMaxRGB(block, minColor, maxColor);

    // Inset the min and max values
    InsetMinMaxRGB(minColor, maxColor, colorScale);

    // Pack our colors into uints
    uint minColor565 = ColorTo565(colorScale * minColor);
    uint maxColor565 = ColorTo565(colorScale * maxColor);

    uint indices = 0;
    if (minColor565 < maxColor565)
    {
        indices = GetIndicesRGB(block, minColor, maxColor);
    }

    return uint2((minColor565 << 16) | maxColor565, indices);
}

public uint4 CompressBC3Block(float3 blockRGB[16], float blockA[16], float valueScale = 1.0f)
{
    float3 minColor, maxColor;
    float minA, maxA;
    GetMinMaxRGB(blockRGB, minColor, maxColor);
    GetMinMaxChannel(blockA, minA, maxA);

    // Inset the min and max color values. We don't inset the alpha values
    //  because, while it may reduce the RMS error, it has a tendency to turn
    //  fully opaque texels partially transparent, which is probably not desirable.
    InsetMinMaxRGB(minColor, maxColor, valueScale);

    // Pack our colors and alpha values into uints
    uint minColor565 = ColorTo565(valueScale * minColor);
    uint maxColor565 = ColorTo565(valueScale * maxColor);
    uint minAPacked = round(minA * valueScale * 255.0f);
    uint maxAPacked = round(maxA * valueScale * 255.0f);

    uint indices = 0;
    if (minColor565 < maxColor565)
    {
        indices = GetIndicesRGB(blockRGB, minColor, maxColor);
    }

    uint2 outA = uint2((minAPacked << 8) | maxAPacked, 0);
    if (minAPacked < maxAPacked)
    {
        GetIndicesAlpha(blockA, minA, maxA, outA);
    }

    return uint4(outA.x, outA.y, (minColor565 << 16) | maxColor565, indices);
}
} // namespace Metallic.BlockCompression
