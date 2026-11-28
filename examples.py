"""Build example YAE1 files from readable instruction lists."""
import argparse
import struct
from pathlib import Path

OPCODES = {
    "HALT": 0, "ADD": 1, "MUL": 2, "JLT10": 3, "SET": 4, "JZ": 5, "JMP": 6,
    "SUB": 7, "AND": 8, "DIV": 9, "LOAD": 10, "STORE": 11, "ADDR": 12, "MODR": 13,
}

EXAMPLES = {
    # r0 = a, r1 = b, r2 = a % b
    "gcd": """
        STORE 0
        SET 1071
        STORE 1
    loop:
        LOAD 1
        JZ done
        LOAD 0
        MODR 1
        STORE 2
        LOAD 1
        STORE 0
        LOAD 2
        STORE 1
        JMP loop
    done:
        LOAD 0
        HALT
    """,
    # r0 = remaining, r1 = F(k), r2 = F(k+1), r3 = sum
    "fibonacci": """
        STORE 0
        SET 1
        STORE 2
    loop:
        LOAD 0
        JZ done
        SUB 1
        STORE 0
        LOAD 1
        ADDR 2
        STORE 3
        LOAD 2
        STORE 1
        LOAD 3
        STORE 2
        JMP loop
    done:
        LOAD 1
        HALT
    """,
    # r0 = n, r1 = number of steps. Input zero yields zero.
    "collatz": """
        JZ done
        STORE 0
    loop:
        LOAD 0
        SUB 1
        JZ done
        LOAD 0
        AND 1
        JZ even
        LOAD 0
        MUL 3
        ADD 1
        JMP count
    even:
        LOAD 0
        DIV 2
    count:
        STORE 0
        LOAD 1
        ADD 1
        STORE 1
        JMP loop
    done:
        LOAD 1
        HALT
    """,
    # Count divisors in [2, 257]. r0 = candidate, r1 = divisor, r2 = count.
    "swarm": """
        STORE 0
        SET 2
        STORE 1
    check:
        LOAD 0
        MODR 1
        JZ found
        JMP advance
    found:
        LOAD 2
        ADD 1
        STORE 2
    advance:
        LOAD 1
        ADD 1
        STORE 1
        SUB 258
        JZ done
        JMP check
    done:
        LOAD 2
        HALT
    """,
}


def assemble(source):
    labels = {}
    instructions = []
    for line in source.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.endswith(":"):
            labels[line[:-1]] = len(instructions)
        else:
            mnemonic, *arguments = line.split()
            instructions.append((OPCODES[mnemonic], arguments[0] if arguments else "0"))
    width = 4
    height = (len(instructions) + width - 1) // width
    data = bytearray(struct.pack("<4s2I", b"YAE1", width, height))
    for opcode, argument in instructions:
        operand = labels[argument] if argument in labels else int(argument)
        data += struct.pack("<2I", opcode, operand)
    data += bytes(8 * (width * height - len(instructions)))
    return bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for name, source in EXAMPLES.items():
        path = args.directory / f"{name}.yae"
        with path.open("xb") as output:
            output.write(assemble(source))
        print(path)


if __name__ == "__main__":
    main()
