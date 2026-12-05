float baseline(float x)
{
    return sqrt(1.0f + x) - 1.0f;
}

float candidate(float x)
{
    return x / (sqrt(1.0f + x) + 1.0f);
}
