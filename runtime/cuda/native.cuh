#pragma once
#include "base.cuh"

template <bool MX> DEV void product(float* c, uint4 w, U x, U y, U sw, U sa) {
// byte-id=0, thread-id=0. Even lanes supply the first eight A rows.
#define OPERANDS "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};"
#define REGISTERS : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) \
                      : "r"(w.x),"r"(w.y),"r"(w.z),"r"(w.w),"r"(x),"r"(y),"r"(sw),"r"(sa)
    if (MX)
        asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32."
            "ue8m0 " OPERANDS REGISTERS);
    else
        asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32."
            "ue4m3 " OPERANDS REGISTERS);
#undef REGISTERS
#undef OPERANDS
}
