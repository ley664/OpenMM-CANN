#pragma once

// Scalar math for the Ascend vector core's scalar execution unit.
__aicore__ inline float positiveSqrt(float x) {
    if (x == 0) return 0;
    union { float value; unsigned bits; } guess;
    guess.value = x;
    guess.bits = (guess.bits >> 1) + 0x1fc00000u;
    for (int iteration = 0; iteration < 4; ++iteration)
        guess.value = 0.5f * (guess.value + x / guess.value);
    return guess.value;
}

__aicore__ inline float logUnitInterval(float x) {
    // x = mantissa * 2^exponent, with mantissa in [1,2).
    union { float value; unsigned bits; } parts;
    parts.value = x;
    int exponent = static_cast<int>(parts.bits >> 23) - 127;
    parts.bits = (parts.bits & 0x007fffffu) | 0x3f800000u;
    float y = (parts.value - 1) / (parts.value + 1);
    float y2 = y*y;
    float series = 1.0f/9;
    for (int k = 7; k >= 1; k -= 2)
        series = 1.0f/k + y2*series;
    return exponent*0.69314718056f + 2*y*series;
}
