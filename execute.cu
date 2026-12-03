// File layout: "YAE1", width, height, then width*height 64-bit cells.
// Each cell contains an opcode followed by a 32-bit unsigned operand.
__device__ __forceinline__ bool instruction(unsigned opcode, unsigned operand, unsigned& value,
                                            unsigned* registers, unsigned& pc, unsigned& status) {
    switch (opcode) {
        case 0: status = 0; return false;                            // HALT
        case 1: value += operand; return true;                       // ADD
        case 2: value *= operand; return true;                       // MUL
        case 3: if (value < 10) pc = operand; return true;            // JLT10
        case 4: value = operand; return true;                        // SET
        case 5: if (!value) pc = operand; return true;               // JZ
        case 6: pc = operand; return true;                           // JMP
        case 7: value -= operand; return true;                       // SUB
        case 8: value &= operand; return true;                       // AND
        case 9:                                                     // DIV
            if (!operand) { status = 6; return false; }
            value /= operand;
            return true;
        case 10: case 11: case 12: case 13:                         // LOAD / STORE / ADDR / MODR
            if (operand >= 4) { status = 5; return false; }
            if (opcode == 10) value = registers[operand];
            if (opcode == 11) registers[operand] = value;
            if (opcode == 12) value += registers[operand];
            if (opcode == 13) {
                if (!registers[operand]) { status = 6; return false; }
                value %= registers[operand];
            }
            return true;
        default: status = 4; return false;
    }
}

extern "C" __global__ void execute(const unsigned int* file,
                                  unsigned int cell_count,
                                  const unsigned int* inputs,
                                  unsigned int* results,
                                  unsigned int count) {
    unsigned int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= count) return;

    unsigned int value = inputs[lane];
    unsigned int registers[4] = {};
    unsigned int pc = 0;
    unsigned int status = 1; // Step limit
    unsigned int steps = 0;
#ifndef YAE1_SPECIALIZED
    const unsigned int width = file[1];
    const unsigned int height = file[2];
    if (file[0] != 0x31454159 || !width || !height ||
        (unsigned long long)width * height != cell_count) {
        status = 2;
    } else
#endif
    {
        while (steps < 4096) {
            if (pc >= cell_count) {
                status = 3;
                break;
            }
            ++steps;
#ifdef YAE1_SPECIALIZED
            bool more = false;
            switch (pc++) {
                /* YAE1_SPECIALIZED_CASES */
                default: status = 3; break;
            }
            if (!more) break;
#else
            const unsigned int offset = 3 + 2 * pc++;
            if (!instruction(file[offset], file[offset + 1], value, registers, pc, status)) break;
#endif
        }
    }
    results[3 * lane] = status;
    results[3 * lane + 1] = value;
    results[3 * lane + 2] = steps;
#ifdef YAE_TRACE_SMS
    if (threadIdx.x == 0) {
        unsigned int sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        results[3 * count + blockIdx.x] = sm;
    }
#endif
}
