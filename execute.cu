// File layout: "YAE1", width, height, then width*height 64-bit cells.
// Each cell contains an opcode followed by a 32-bit unsigned operand.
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
    const unsigned int width = file[1];
    const unsigned int height = file[2];
    if (file[0] != 0x31454159 || !width || !height ||
        (unsigned long long)width * height != cell_count) {
        status = 2;
    } else {
        while (steps < 4096) {
            if (pc >= cell_count) {
                status = 3;
                break;
            }
            const unsigned int offset = 3 + 2 * pc;
            const unsigned int opcode = file[offset];
            const unsigned int operand = file[offset + 1];
            ++steps;
            ++pc;
            switch (opcode) {
                case 0: status = 0; break;                 // HALT
                case 1: value += operand; continue;        // ADD
                case 2: value *= operand; continue;        // MUL
                case 3: if (value < 10) pc = operand; continue; // JLT10
                case 4: value = operand; continue;             // SET
                case 5: if (!value) pc = operand; continue;   // JZ
                case 6: pc = operand; continue;               // JMP
                case 7: value -= operand; continue;            // SUB
                case 8: value &= operand; continue;            // AND
                case 9:                                        // DIV
                    if (!operand) { status = 6; break; }
                    value /= operand;
                    continue;
                case 10:                                      // LOAD
                case 11:                                      // STORE
                case 12:                                      // ADDR
                case 13:                                      // MODR
                    if (operand >= 4) { status = 5; break; }
                    if (opcode == 10) value = registers[operand];
                    if (opcode == 11) registers[operand] = value;
                    if (opcode == 12) value += registers[operand];
                    if (opcode == 13) {
                        if (!registers[operand]) { status = 6; break; }
                        value %= registers[operand];
                    }
                    continue;
                default: status = 4; break;
            }
            break;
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
