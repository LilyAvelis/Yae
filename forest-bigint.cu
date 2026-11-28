// One CUDA worker per forest. Ordinary binary arithmetic is deliberately
// independent of the prime atlas, with full carry chains and exact division.
constexpr unsigned OK = 0, BAD_INPUT = 1, CAPACITY = 2, NONEXACT = 3;
constexpr unsigned MAX_WORD = ~0u;

__device__ unsigned multiply_word(unsigned *limbs, unsigned &used, unsigned cap, unsigned word) {
    unsigned carry = 0;
    for (unsigned i=0; i<used; ++i) {
        unsigned long long value = (unsigned long long)limbs[i]*word + carry;
        limbs[i] = (unsigned)value;
        carry = (unsigned)(value>>32);
    }
    if (carry) {
        if (used==cap) return CAPACITY;
        limbs[used++] = carry;
    }
    return OK;
}

__device__ unsigned divide_word(unsigned *limbs, unsigned &used, unsigned divisor) {
    unsigned shift=__ffs(divisor)-1;
    unsigned low_mask=(1u<<shift)-1;
    if (limbs[0]&low_mask) return NONEXACT;
    unsigned odd=divisor>>shift;
    // An odd word is its own inverse modulo 8. Newton iteration doubles
    // the number of correct bits each time, with u32 wraparound.
    unsigned inverse=odd;
    #pragma unroll
    for (unsigned k=0;k<4;++k) inverse*=2u-odd*inverse;
    unsigned carry=0;
    for (unsigned i=0; i<used; ++i) {
        unsigned value=limbs[i]>>shift;
        if (shift && i+1<used) value|=limbs[i+1]<<(32-shift);
        unsigned q=(value-carry)*inverse;
        carry=(unsigned)(((unsigned long long)q*odd+carry)>>32);
        limbs[i]=q;
    }
    while (used>1 && limbs[used-1]==0) --used;
    return carry==0 ? OK : NONEXACT;
}

__device__ unsigned shift_left(unsigned *limbs,unsigned &used,unsigned cap,unsigned shift) {
    if (shift==0) return OK;
    unsigned words=shift/32, bits=shift%32;
    unsigned extra=bits!=0 && (limbs[used-1]>>(32-bits))!=0;
    if ((unsigned long long)used+words+extra>cap) return CAPACITY;
    if (extra) limbs[used+words]=limbs[used-1]>>(32-bits);
    for (unsigned i=used; i!=0;) {
        --i;
        unsigned value=limbs[i]<<bits;
        if (bits && i) value|=limbs[i-1]>>(32-bits);
        limbs[i+words]=value;
    }
    for (unsigned i=0;i<words;++i) limbs[i]=0;
    used+=words+extra;
    return OK;
}

__device__ unsigned init(unsigned *out, unsigned capacity, unsigned *meta) {
    meta[0]=0;
    meta[1]=CAPACITY;
    if (capacity==0) return CAPACITY;
    for (unsigned i=0; i<capacity; ++i) out[i]=0;
    out[0]=1;
    return OK;
}

__device__ unsigned factorial_quotient(const unsigned *sizes, unsigned n, unsigned *out,
                                      unsigned capacity, unsigned &used) {
    for (unsigned i=0; i<n; ++i) {
        if (sizes[i]==0 || sizes[i]>n) return BAD_INPUT;
    }
    // Consolidate neighboring word factors where they fit one word.
    // Every partial denominator still divides n! for a valid forest.
    unsigned word=1;
    for (unsigned i=1; i<n; ++i) {
        unsigned next=i+1;
        if (word>MAX_WORD/next) {
            unsigned status=multiply_word(out,used,capacity,word);
            if (status) return status;
            word=1;
        }
        word*=next;
    }
    if (word>1) {
        unsigned status=multiply_word(out,used,capacity,word);
        if (status) return status;
    }
    word=1;
    for (unsigned i=0; i<n; ++i) {
        unsigned next=sizes[i];
        if (word>MAX_WORD/next) {
            unsigned status=divide_word(out,used,word);
            if (status) return status;
            word=1;
        }
        word*=next;
    }
    return word>1 ? divide_word(out,used,word) : OK;
}

extern "C" __global__ void forest_binary(const unsigned *sizes, unsigned n, unsigned *out,
                                          unsigned capacity, unsigned *meta) {
    if (threadIdx.x!=0) return;
    sizes+=(unsigned long long)blockIdx.x*n;
    out+=(unsigned long long)blockIdx.x*capacity;
    meta+=2ull*blockIdx.x;
    if (init(out,capacity,meta)) return;
    unsigned used=1;
    unsigned status=factorial_quotient(sizes,n,out,capacity,used);
    meta[0]=status==OK ? used : 0;
    meta[1]=status;
}

__device__ unsigned exponent_product(const unsigned *exponents, unsigned n, unsigned *out,
                                      unsigned capacity, unsigned &used) {
    if (exponents[0] || (n>=1 && exponents[1])) return BAD_INPUT;
    unsigned word=1;
    for (unsigned i=2; i<n; ++i) {
        unsigned p=i+1;
        unsigned remaining=exponents[p];
        if (!remaining) continue;
        unsigned limit=MAX_WORD/p;
        while (remaining) {
            if (word>limit) {
                unsigned status=multiply_word(out,used,capacity,word);
                if (status) return status;
                word=1;
            }
            word*=p;
            --remaining;
        }
    }
    if (word>1) {
        unsigned status=multiply_word(out,used,capacity,word);
        if (status) return status;
    }
    return n>=2 ? shift_left(out,used,capacity,exponents[2]) : OK;
}

extern "C" __global__ void forest_from_exponents(const unsigned *exponents, unsigned n, unsigned *out,
                                                  unsigned capacity, unsigned *meta) {
    if (threadIdx.x!=0) return;
    exponents+=(unsigned long long)blockIdx.x*(1ull+n);
    out+=(unsigned long long)blockIdx.x*capacity;
    meta+=2ull*blockIdx.x;
    if (init(out,capacity,meta)) return;
    unsigned used=1;
    unsigned status=exponent_product(exponents,n,out,capacity,used);
    meta[0]=status==OK ? used : 0;
    meta[1]=status;
}
