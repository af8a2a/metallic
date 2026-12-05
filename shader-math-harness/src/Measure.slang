struct PrecisionRow
{
    float input;
    float baselineValue;
    float candidateValue;
};

[shader("compute")]
[numthreads(64, 1, 1)]
void measurePrecision(uint3 tid : SV_DispatchThreadID, uniform RWStructuredBuffer<PrecisionRow> rows)
{
    uint count, stride;
    rows.GetDimensions(count, stride);
    if (tid.x >= count)
        return;

    float x = rows[tid.x].input;
    rows[tid.x].baselineValue = baseline(x);
    rows[tid.x].candidateValue = candidate(x);
}
