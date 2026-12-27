@verified
def high_bytes(src: Slice[u8], dst: MutSlice[u8]) -> i64:
    requires(len(dst) <= 100000000)
    requires(len(src) == 2 * len(dst))
    for i in range(0, len(dst)):
        dst[i] = src[2 * i + 1]
    return len(dst)
