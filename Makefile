all: bench
bench: bench.c mtlgemm.mm mtlgemm.h
	clang++ -O3 -std=c++17 -ObjC++ -c mtlgemm.mm -o mtlgemm.o
	clang -O3 -c bench.c -o bench.o
	clang++ bench.o mtlgemm.o -o bench -framework Metal -framework Foundation
clean:
	rm -f *.o bench
.PHONY: all clean
