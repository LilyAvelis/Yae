// A forest owns 2*leafcap radix-2^16 digits and leafcap length slots.
// Every level doubles the digit stride while halving the active groups.
constexpr unsigned MAX_LEAF = ~0u;
constexpr unsigned DIGIT_MASK = 65535u;
constexpr unsigned PRODUCT_OK = 0, PRODUCT_BAD_INPUT = 1, PRODUCT_CAPACITY = 2;

__device__ bool write_leaf(unsigned *values, unsigned *lengths,
                           unsigned &count, unsigned cap, unsigned word) {
    if (count==cap) return false;
    unsigned high=word>>16;
    values[2*count]=word&DIGIT_MASK;
    if (high) values[2*count+1]=high;
    lengths[count++]=high ? 2:1;
    return true;
}

extern "C" __global__ void forest_product_leaves(
        const unsigned *exponents, unsigned n, unsigned *values, unsigned *lengths,
        unsigned leafcap, unsigned *scratch_status, unsigned batch) {
    unsigned forest=blockIdx.x*blockDim.x+threadIdx.x;
    if (forest>=batch) return;
    exponents+=(unsigned long long)forest*(n+1ull);
    values+=(unsigned long long)forest*2*leafcap;
    lengths+=(unsigned long long)forest*leafcap;
    for (unsigned i=0;i<leafcap;++i) lengths[i]=0;
    scratch_status[forest]=PRODUCT_BAD_INPUT;
    if (exponents[0] || (n>=1 && exponents[1])) return;
    unsigned word=1, count=0;
    for (unsigned p=2;p<=n;++p) {
        unsigned remaining=exponents[p];
        if (!remaining) continue;
        if (remaining>n) return;
        unsigned limit=MAX_LEAF/p;
        while (remaining) {
            if (word>limit) {
                if (!write_leaf(values,lengths,count,leafcap,word)) {
                    scratch_status[forest]=PRODUCT_CAPACITY;
                    return;
                }
                word=1;
            }
            word*=p;
            --remaining;
        }
    }
    if (word>1 && !write_leaf(values,lengths,count,leafcap,word)) {
        scratch_status[forest]=PRODUCT_CAPACITY;
        return;
    }
    scratch_status[forest]=PRODUCT_OK;
}

extern "C" __global__ void forest_product_coeff(
        const unsigned *values, const unsigned *lengths, unsigned long long *coefficients,
        unsigned input_width, unsigned groups, unsigned leafcap, unsigned batch) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned stride=2*leafcap;
    unsigned forest=i>>(__ffs(stride)-1);
    if (forest>=batch) return;
    unsigned offset=i&(stride-1);
    unsigned width=2*input_width;
    unsigned group=offset>>(__ffs(width)-1);
    if (group>=groups) return;
    unsigned digit=offset&(width-1);
    const unsigned *used=lengths+(unsigned long long)forest*leafcap+2*group;
    unsigned la=used[0], lb=used[1];
    if (digit>=la+lb) return;
    const unsigned *a=values+(unsigned long long)forest*stride+2*group*input_width;
    const unsigned *b=a+input_width;
    if (!la) {
        coefficients[i]=b[digit];
    } else if (!lb) {
        coefficients[i]=a[digit];
    } else {
        unsigned start=digit>=lb ? digit-lb+1:0;
        unsigned end=min(digit+1,la);
        unsigned long long coefficient=0;
        for (unsigned j=start;j<end;++j) {
            // Each u16*u16 product fits u32. The sum fits u64 because the
            // number of live digits is bounded by the u32 stride.
            coefficient+=(unsigned long long)(a[j]*b[digit-j]);
        }
        coefficients[i]=coefficient;
    }
}

extern "C" __global__ void forest_product_carry(
        const unsigned long long *coefficients, const unsigned *old_lengths,
        unsigned *out, unsigned *new_lengths, unsigned input_width,
        unsigned groups, unsigned leafcap, unsigned batch) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned forest=i>>(__ffs(groups)-1);
    if (forest>=batch) return;
    unsigned group=i&(groups-1);
    unsigned width=2*input_width;
    unsigned long long start=(unsigned long long)forest*2*leafcap+group*width;
    const unsigned *used=old_lengths+(unsigned long long)forest*leafcap+2*group;
    unsigned bound=used[0]+used[1];
    unsigned length=0;
    unsigned long long carry=0;
    for (unsigned j=0;j<bound;++j) {
        unsigned long long value=coefficients[start+j]+carry;
        unsigned digit=(unsigned)value&DIGIT_MASK;
        out[start+j]=digit;
        if (digit) length=j+1;
        carry=value>>16;
    }
    new_lengths[(unsigned long long)forest*leafcap+group]=length;
}

extern "C" __global__ void forest_product_output(
        const unsigned *values, const unsigned *lengths, const unsigned *scratch_status,
        unsigned leafcap, unsigned *out, unsigned capacity, unsigned *meta, unsigned batch) {
    if (!capacity) return;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned forest=i/capacity;
    if (forest>=batch) return;
    unsigned word=i%capacity;
    unsigned length=lengths[(unsigned long long)forest*leafcap];
    unsigned used=length ? (length+1)/2:1;
    unsigned status=scratch_status[forest];
    if (!status && used>capacity) status=PRODUCT_CAPACITY;
    if (word==0) {
        meta[2ull*forest]=status ? 0:used;
        meta[2ull*forest+1]=status;
    }
    unsigned value=0;
    if (!status) {
        if (!length && word==0) value=1;
        if (2*word<length) {
            const unsigned *digits=values+(unsigned long long)forest*2*leafcap;
            value=digits[2*word];
            if (2*word+1<length) value|=digits[2*word+1]<<16;
        }
    }
    out[i]=value;
}

__device__ __forceinline__ unsigned forest_product_word(const unsigned *digits,
        unsigned length, unsigned word) {
    if (length==0) return word==0; // The empty product is one.
    unsigned index=2*word;
    if (index>=length) return 0;
    unsigned value=digits[index];
    if (index+1<length) value|=digits[index+1]<<16;
    return value;
}

// Convert the odd product to u32 limbs and restore 2^e in the same output pass.
extern "C" __global__ void forest_product_output_shifted(
        const unsigned *values, const unsigned *lengths, const unsigned *scratch_status,
        unsigned leafcap, unsigned *out, unsigned capacity, unsigned *meta, unsigned batch,
        const unsigned *exponents, unsigned n) {
    if (!capacity) return;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned forest=i/capacity;
    if (forest>=batch) return;
    unsigned word=i%capacity;
    unsigned length=lengths[(unsigned long long)forest*leafcap];
    unsigned status=scratch_status[forest];
    unsigned shift=n>=2 ? exponents[(unsigned long long)forest*(n+1ull)+2]:0;
    unsigned whole=shift/32, bits=shift%32;
    unsigned used=length ? (length+1)/2:1;
    const unsigned *digits=values+(unsigned long long)forest*2*leafcap;
    unsigned long long total=(unsigned long long)whole+used;
    if (!status && bits && (forest_product_word(digits,length,used-1)>>(32-bits))) ++total;
    if (!status && total>capacity) status=PRODUCT_CAPACITY;
    if (word==0) {
        meta[2ull*forest]=status ? 0:(unsigned)total;
        meta[2ull*forest+1]=status;
    }
    unsigned value=0;
    if (!status && word>=whole && word<total) {
        unsigned source=word-whole;
        value=forest_product_word(digits,length,source)<<bits;
        if (bits && source) value|=forest_product_word(digits,length,source-1)>>(32-bits);
    }
    out[i]=value;
}
