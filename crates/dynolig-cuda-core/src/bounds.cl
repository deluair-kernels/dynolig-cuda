// IEEE-754 order keys preserve double comparisons even on GPUs without fp64.
__kernel void bounds(__global const ulong *profit, __global const ulong *cutoff,
                     __global uint *counts, uint firms) {
    size_t candidate = get_global_id(0), draw = get_global_id(1);
    uint profiles = 1u << firms;
    size_t base = candidate * profiles * firms;
    size_t out = candidate * (2 * profiles + 1);
    uint found = 0, last = 0;
    for (uint mask = 0; mask < profiles; ++mask) {
        uint i = 0;
        for (; i < firms; ++i) {
            uint bit = 1u << i;
            ulong gain = profit[base + (mask & ~bit) * firms + i];
            ulong threshold = cutoff[draw * firms + i];
            if ((mask & bit) ? gain < threshold : gain > threshold) break;
        }
        if (i == firms) {
            atomic_inc(&counts[out + profiles + mask]);
            ++found;
            last = mask;
        }
    }
    if (found == 1) atomic_inc(&counts[out + last]);
    if (found == 0) atomic_inc(&counts[out + 2 * profiles]);
}
