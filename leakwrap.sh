#!/bin/bash
# Run one MPI rank under macOS leaks; one report per rank
rank=${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-0}}   # Open MPI or MPICH
export MallocStackLogging=1                     # record a stack for every allocation
exec leaks --atExit -- "$@" > leaks.rank${rank}.txt 2>&1


# example
# petscmpiexec -n 2 ./leakwrap.sh ./program_name -malloc_debug false -np 1