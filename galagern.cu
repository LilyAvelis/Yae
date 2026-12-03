// Concatenated after object-link.cu and object-program.cu. The command and
// resident store are the only inputs. No per-stage host dispatch is needed.
namespace galagern {

enum Status : unsigned { Ok, Syntax, WrongType, BadTicks, CorruptStore, UnknownName, PublishFailed };
enum Object : unsigned { Empty, State, Map, Graph, Rows };
enum Opcode : unsigned {
    Invalid, MakeMap, MakeGraph, Run, Resume, Inspect, StateRows,
    TableLookup, TableFilter, TableCount, TableGroup
};

constexpr unsigned MAX_COMMAND_BYTES = 256;
constexpr unsigned MAX_OPERATIONS = MAX_COMMAND_BYTES / 9;
constexpr unsigned MAX_TICKS = 65535;

struct Name {
    unsigned start;
    unsigned length;
};

struct Instruction {
    Opcode opcode;
    unsigned ticks;
    Name input;
    Name output;
};

__device__ bool whitespace(unsigned char value) {
    return value == ' ' || value == '\t' || value == '\r' || value == '\n';
}

__device__ bool ascii_digit(unsigned char value) {
    return value >= '0' && value <= '9';
}

__device__ unsigned glyph(const unsigned char *text) {
    return (static_cast<unsigned>(text[0]) << 16)
         | (static_cast<unsigned>(text[1]) << 8)
         | text[2];
}

__device__ Opcode read_opcode(const unsigned char *text) {
    const unsigned a = glyph(text);
    const unsigned b = glyph(text + 3);
    const unsigned c = glyph(text + 6);
    if (b == 0xe8a1a8) {                                      // 表
        if (a == 0xe69fa5 && c == 0xe994ae) return TableLookup;  // 查表键
        if (a == 0xe7ad9b && c == 0xe580bc) return TableFilter;  // 筛表值
        if (a == 0xe8aea1 && c == 0xe695b0) return TableCount;   // 计表数
        if (a == 0xe7bb84 && c == 0xe6b187) return TableGroup;   // 组表汇
    }
    if (a == 0xe69fa5 && b == 0xe68081 && c == 0xe580bc) return StateRows; // 查态值
    if (a == 0xe69fa5 && b == 0xe789a9 && c == 0xe8bfb0) return Inspect;  // 查物述
    if (a == 0xe4bd9c && b == 0xe68081 && c == 0xe5868d) return Resume;   // 作态再
    if (a != 0xe4bd9c || b != 0xe59bbe) return Invalid;                     // 作图
    if (c == 0xe6a0b7) return MakeMap;                                     // 样
    if (c == 0xe993be) return MakeGraph;                                   // 链
    if (c == 0xe8a18c) return Run;                                         // 行
    return Invalid;
}

constexpr unsigned NAME_BYTES = 28;
constexpr unsigned NAME_WORDS = NAME_BYTES / 4;

__device__ void skip_space(const unsigned char *command, unsigned length, unsigned &at) {
    while (at < length && whitespace(command[at])) ++at;
}

__device__ bool read_name(const unsigned char *command, unsigned length, unsigned &at, Name &name) {
    name.start = at;
    while (at < length) {
        unsigned byte = command[at];
        bool letter = (byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') || byte == '_';
        if (letter || (at != name.start && ascii_digit(byte))) {
            ++at;
        } else if (byte >= 0xe3 && byte <= 0xe9 && length - at >= 3) {
            unsigned middle = command[at + 1], last = command[at + 2];
            if ((middle & 0xc0) != 0x80 || (last & 0xc0) != 0x80) return false;
            unsigned scalar = ((byte & 15) << 12) | ((middle & 63) << 6) | (last & 63);
            if ((scalar < 0x3400 || scalar > 0x4dbf) && (scalar < 0x4e00 || scalar > 0x9fff))
                break;
            at += 3;
        } else {
            break;
        }
    }
    name.length = at - name.start;
    return name.length > 0 && name.length <= NAME_BYTES;
}

__device__ Status parse(
    const unsigned char *command, unsigned length,
    Instruction *instructions, unsigned &count
) {
    if (length == 0 || length > MAX_COMMAND_BYTES) return Syntax;
    unsigned at = 0;
    while (true) {
        skip_space(command, length, at);
        if (length - at < 9 || count == MAX_OPERATIONS) return Syntax;
        Instruction instruction = {read_opcode(command + at), 0, {0, 0}, {0, 0}};
        if (instruction.opcode == Invalid) return Syntax;
        at += 9;
        unsigned end_opcode = at;
        skip_space(command, length, at);
        if (at < length && command[at] == '$') {
            if (at == end_opcode || instruction.opcode == MakeMap) return Syntax;
            ++at;
            if (!read_name(command, length, at, instruction.input)) return Syntax;
            end_opcode = at;
            skip_space(command, length, at);
        }
        if (instruction.opcode == Run || instruction.opcode == Resume ||
            instruction.opcode == TableFilter) {
            if (at == end_opcode || at == length || !ascii_digit(command[at])) return Syntax;
            const unsigned limit = instruction.opcode == TableFilter ? ~0U : MAX_TICKS;
            do {
                const unsigned digit = command[at] - '0';
                if (instruction.ticks > (limit - digit) / 10)
                    return instruction.opcode == TableFilter ? Syntax : BadTicks;
                instruction.ticks = instruction.ticks * 10 + digit;
                ++at;
            } while (at < length && ascii_digit(command[at]));
            skip_space(command, length, at);
        }
        if (length - at >= 2 && command[at] == '-' && command[at + 1] == '>') {
            at += 2;
            skip_space(command, length, at);
            if (!read_name(command, length, at, instruction.output)) return Syntax;
            skip_space(command, length, at);
        }
        instructions[count++] = instruction;
        if (at == length) return Ok;
        if (command[at++] != '|') return Syntax;
    }
}
constexpr unsigned STORE_WORDS = 32;
constexpr unsigned NAMED_SLOTS = 4;
constexpr unsigned SLOT_WORDS = 1 + NAME_WORDS + STORE_WORDS;
constexpr unsigned RESIDENT_WORDS = STORE_WORDS + NAMED_SLOTS * SLOT_WORDS;
static_assert(RESIDENT_WORDS == 192, "Galagern interpreter ABI");
constexpr unsigned OBJECTS = 2;
constexpr unsigned RULES = 1;
constexpr unsigned OBJECT_AT = 8;
constexpr unsigned RULE_AT = 16;
constexpr unsigned LINK_AT = 20;

__device__ uint4 read_word4(const unsigned *p) {
    return make_uint4(p[0], p[1], p[2], p[3]);
}

__device__ void write_word4(unsigned *p, uint4 word) {
    p[0] = word.x;
    p[1] = word.y;
    p[2] = word.z;
    p[3] = word.w;
}

__device__ void sample_map(unsigned *store) {
    // The two-object swap from Astra DAO 0.1 graph_ref.py::_demo.
    for (unsigned i = 0; i < STORE_WORDS; ++i) store[i] = 0;
    store[0] = Map;
    store[1] = OBJECTS;
    store[3] = 1;
    store[4] = 2;
    write_word4(store + OBJECT_AT, make_uint4(1, 2, 1, 1));
    write_word4(store + OBJECT_AT + 4, make_uint4(2, 1, 2, 1));
    write_word4(store + RULE_AT, make_uint4(0, 0, 0, 0));
}

__device__ unsigned resolve_export(const uint4 *objects, unsigned id) {
    if (id == 0) return OBJECTS;
    for (unsigned i = 0; i < OBJECTS; ++i) {
        if (objects[i].x == id) return i;
    }
    return OBJECTS;
}

__device__ Status link_graph(const unsigned *store, uint4 *links) {
    if (store[1] != OBJECTS) return CorruptStore;
    const uint4 objects[OBJECTS] = {
        read_word4(store + OBJECT_AT), read_word4(store + OBJECT_AT + 4)
    };
    if (objects[0].x == 0 || objects[1].x == 0 || objects[0].x == objects[1].x)
        return CorruptStore;
    for (unsigned i = 0; i < RULES; ++i) {
        const uint4 rule = read_word4(store + RULE_AT + 4 * i);
        if (rule.x > 2 || rule.w != 0) return CorruptStore;
    }
    for (unsigned i = 0; i < OBJECTS; ++i) {
        const unsigned left = resolve_export(objects, objects[i].y);
        const unsigned right = resolve_export(objects, objects[i].z);
        if (left >= OBJECTS || right >= OBJECTS || objects[i].w == 0 || objects[i].w > RULES)
            return CorruptStore;
        links[i] = make_uint4(left, right, objects[i].w - 1, 0);
    }
    return Ok;
}

__device__ Status check_store(const unsigned *store) {
    const unsigned type = store[0];
    if (type == Empty) return store[1] == 0 && store[2] == 0 ? Ok : CorruptStore;
    if (type > Rows || ((type == Map || type == Graph) && store[2] != 0)) return CorruptStore;
    uint4 links[OBJECTS];
    const Status status = link_graph(store, links);
    if (status != Ok || type == Map) return status;
    for (unsigned i = 0; i < OBJECTS; ++i) {
        const uint4 current = read_word4(store + LINK_AT + 4 * i);
        if (current.x != links[i].x || current.y != links[i].y ||
            current.z != links[i].z || current.w != links[i].w) return CorruptStore;
    }
    return Ok;
}


__device__ unsigned *named_slot(unsigned *store, unsigned i) {
    return store + STORE_WORDS + i * SLOT_WORDS;
}

__device__ unsigned *find_name(const unsigned char *command, Name name, unsigned *store) {
    for (unsigned i = 0; i < NAMED_SLOTS; ++i) {
        unsigned *slot = named_slot(store, i);
        if (slot[0] != name.length) continue;
        bool matches = true;
        for (unsigned byte = 0; byte < name.length; ++byte) {
            unsigned value = slot[1 + byte / 4] >> (8 * (byte % 4));
            if ((value & 255) != command[name.start + byte]) {
                matches = false;
                break;
            }
        }
        if (matches) return slot;
    }
    return nullptr;
}

__device__ Status publish(const unsigned char *command, Name name, unsigned *store) {
    if (find_name(command, name, store)) return PublishFailed;
    for (unsigned i = 0; i < NAMED_SLOTS; ++i) {
        unsigned *slot = named_slot(store, i);
        if (slot[0] != 0) continue;
        slot[0] = name.length;
        for (unsigned j = 0; j < NAME_WORDS; ++j) slot[1 + j] = 0;
        for (unsigned byte = 0; byte < name.length; ++byte) {
            unsigned value = command[name.start + byte];
            slot[1 + byte / 4] |= value << (8 * (byte % 4));
        }
        for (unsigned j = 0; j < STORE_WORDS; ++j) slot[1 + NAME_WORDS + j] = store[j];
        return Ok;
    }
    return PublishFailed;
}

__device__ Status prepare_stage(const unsigned char *command, const Instruction instruction,
                                 unsigned *store, unsigned &dispatched_ticks) {
    if (instruction.input.length) {
        const unsigned *slot = find_name(command, instruction.input, store);
        if (!slot) return UnknownName;
        for (unsigned i = 0; i < STORE_WORDS; ++i) store[i] = slot[1 + NAME_WORDS + i];
        const Status status = check_store(store);
        if (status != Ok) return status;
    }
    switch (instruction.opcode) {
        case MakeMap:
            sample_map(store);
            return Ok;
        case MakeGraph: {
            if (store[0] != Map) return WrongType;
            uint4 links[OBJECTS];
            const Status status = link_graph(store, links);
            if (status != Ok) return status;
            for (unsigned i = 0; i < OBJECTS; ++i)
                write_word4(store + LINK_AT + 4 * i, links[i]);
            store[0] = Graph;
            return Ok;
        }
        case Run:
        case Resume:
            if (store[0] != (instruction.opcode == Run ? Graph : State)) return WrongType;
            if (instruction.ticks > MAX_TICKS - dispatched_ticks ||
                instruction.ticks > ~0U - store[2]) return BadTicks;
            dispatched_ticks += instruction.ticks;
            return Ok;
        case Inspect:
            return store[0] == Empty ? WrongType : Ok;
        case StateRows:
            if (store[0] != State) return WrongType;
            store[0] = Rows;
            return Ok;
        default:
            return Syntax;
    }
}

__device__ unsigned apply_rule(unsigned opcode, unsigned a, unsigned b, unsigned previous) {
    // Archive rule IDs are resolved by link_graph. The demo only needs
    // copy_left, while the two other archive opcodes share Yae arithmetic.
    switch (opcode) {
        case 0: return a;
        case 1: return program_step(make_uint4(0, 0, 0, 0), a, b, previous);
        case 2: return program_step(make_uint4(3, 0, 0, 0), a, b, previous);
    }
    return 0;
}

}  // namespace galagern

extern "C" __global__ void galagern_execute(
    const unsigned char *packet, unsigned *result, unsigned *resident
) {
    using namespace galagern;
    // Broadcast textual input, with one independent interpreter per block.
    // Launch only in x, with at least two lanes in each block.
    if (blockDim.x < OBJECTS) return;
    const unsigned length = static_cast<unsigned>(packet[0])
                          | (static_cast<unsigned>(packet[1]) << 8);
    const unsigned char *command = packet + 2;
    result += static_cast<unsigned long long>(blockIdx.x) * 6;
    resident += static_cast<unsigned long long>(blockIdx.x) * RESIDENT_WORDS;
    __shared__ Instruction instructions[MAX_OPERATIONS];
    __shared__ unsigned count;
    __shared__ Status status;
    __shared__ unsigned store[RESIDENT_WORDS];
    __shared__ unsigned state[2][OBJECTS];
    const unsigned lane = threadIdx.x;
    unsigned dispatched_ticks = 0;
    if (lane == 0) {
        count = 0;
        status = parse(command, length, instructions, count);
    }
    __syncthreads();
    if (status == Ok) {
        for (unsigned i = lane; i < RESIDENT_WORDS; i += blockDim.x) store[i] = resident[i];
        __syncthreads();
        if (lane == 0) status = check_store(store);
        __syncthreads();
    }

    for (unsigned i = 0; i < count && status == Ok; ++i) {
        const Instruction instruction = instructions[i];
        if (lane == 0) status = prepare_stage(command, instruction, store, dispatched_ticks);
        __syncthreads();
        if (status != Ok) break;

        if (instruction.opcode == Run || instruction.opcode == Resume) {
            uint4 link = make_uint4(0, 0, 0, 0);
            unsigned opcode = 0;
            if (lane < OBJECTS) {
                link = read_word4(store + LINK_AT + 4 * lane);
                opcode = store[RULE_AT + 4 * link.z];
                state[0][lane] = store[3 + lane];
            }
            __syncthreads();
            for (unsigned tick = 0; tick < instruction.ticks; ++tick) {
                if (lane < OBJECTS) {
                    const unsigned *previous = state[tick & 1];
                    state[(tick + 1) & 1][lane] =
                        apply_rule(opcode, previous[link.x], previous[link.y], previous[lane]);
                }
                __syncthreads();
            }
            if (lane < OBJECTS) store[3 + lane] = state[instruction.ticks & 1][lane];
            if (lane == 0) {
                store[0] = State;
                store[2] += instruction.ticks;
            }
            __syncthreads();
        }

        if (lane == 0 && instruction.output.length)
            status = publish(command, instruction.output, store);
        __syncthreads();
    }

    // Publish the entire session only if every stage completed successfully.
    if (status == Ok) {
        for (unsigned i = lane; i < RESIDENT_WORDS; i += blockDim.x) resident[i] = store[i];
    }
    if (lane == 0) {
        result[0] = status;
        for (unsigned i = 1; i < 6; ++i) result[i] = 0;
        if (status == Ok) {
            for (unsigned i = 0; i < 5; ++i) result[i + 1] = store[i];
        }
    }
}
