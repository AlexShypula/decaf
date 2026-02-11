#!/bin/bash

# Script to compile C files to assembly with different optimization levels
# This creates unlinked assembly files (.s), object files (.o), stripped object files,
# and disassemblies for testing purposes

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[0;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}Compiling C files to assembly, object files, and disassemblies...${NC}"

# Create output directories
mkdir -p asm_output
mkdir -p obj_output
mkdir -p obj_output_stripped
mkdir -p disasm_output
mkdir -p disasm_output_stripped

# Array of source files
sources=("example_1.c" "example_2.c" "example_3.c" "example_4.c")

# Compile each file with O0 and O2 optimization levels
for src in "${sources[@]}"; do
    if [ -f "$src" ]; then
        base="${src%.c}"
        
        echo -e "${GREEN}Processing $src...${NC}"
        
        for opt in "O0" "O2"; do
            echo -e "  ${YELLOW}Optimization level: $opt${NC}"
            
            # 1. Compile to assembly (-S)
            gcc -S -$opt -fno-asynchronous-unwind-tables -fcf-protection=none -o "asm_output/${base}_${opt}.s" "$src"
            echo "    -> asm_output/${base}_${opt}.s (assembly)"
            
            # 2. Compile to object file (-c)
            gcc -c -$opt -fno-asynchronous-unwind-tables -fcf-protection=none -o "obj_output/${base}_${opt}.o" "$src"
            echo "    -> obj_output/${base}_${opt}.o (object file)"
            
            # 3. Disassemble object file with objdump (AT&T syntax)
            objdump -d "obj_output/${base}_${opt}.o" > "disasm_output/${base}_${opt}.asm"
            echo "    -> disasm_output/${base}_${opt}.asm (objdump disassembly)"
            
            # 4. Strip the object file
            cp "obj_output/${base}_${opt}.o" "obj_output_stripped/${base}_${opt}_stripped.o"
            strip "obj_output_stripped/${base}_${opt}_stripped.o"
            echo "    -> obj_output_stripped/${base}_${opt}_stripped.o (stripped object)"
            
            # 5. Disassemble stripped object file (AT&T syntax)
            objdump -d "obj_output_stripped/${base}_${opt}_stripped.o" > "disasm_output_stripped/${base}_${opt}_stripped.asm"
            echo "    -> disasm_output_stripped/${base}_${opt}_stripped.asm (stripped disassembly)"
        done
        echo ""
    else
        echo "Warning: $src not found, skipping..."
    fi
done

echo -e "${BLUE}Done!${NC}"
echo ""
echo "Summary of generated files:"
echo "  Assembly files:              asm_output/"
echo "  Object files:                obj_output/"
echo "  Stripped object files:       obj_output_stripped/"
echo "  Disassemblies:               disasm_output/"
echo "  Stripped disassemblies:      disasm_output_stripped/"

