#include <petscts.h>
#include "petscdm.h"
#include "petscdmlabel.h"
#include "petscds.h"
#include "petscdmda.h"
#include "constants.h"
#include "utils.h"
#include "petscdraw.h"
#include "petscviewer.h"
#include "comm.h"
#include "conv_detection.h"
#include "conv_detection_prime.h"

PetscErrorCode local_comm_async_probe_and_receive(MPI_Comm comm_jacobi_block, Vec *x_block_jacobi, PetscScalar *rcv_buffer, PetscMPIInt vec_local_size, PetscMPIInt rcv_data_flag, PetscMPIInt message_source, PetscMPIInt idx_non_current_block, PetscInt *message_received, PetscMPIInt *other_block_current_iteration, char **pack_buffer);
PetscErrorCode local_comm_async_test_and_send(MPI_Comm comm_jacobi_block, Vec *x_block_jacobi, PetscScalar *send_buffer, MPI_Request *send_data_request, PetscMPIInt vec_local_size, PetscMPIInt send_data_flag, PetscMPIInt message_dest, PetscMPIInt rank_jacobi_block, PetscMPIInt *current_number_of_iterations, char **pack_buffer);
PetscErrorCode local_comm_sync_send_and_receive(Vec *x_block_jacobi, PetscMPIInt vec_local_size, PetscMPIInt message_dest, PetscMPIInt message_source, PetscMPIInt rank_jacobi_block, PetscMPIInt idx_non_current_block);

int main(int argc, char **argv)
{

    /* Row block of the horizontal splitting of matrix A */
    Mat A_block_jacobi = NULL;
    /* Vector of unknown of the linear equation */
    Vec X = NULL;
    /* Rigth hand side of the linear equation */
    Vec B = NULL;
    /* Unitary vector */
    Vec U = NULL;

    Mat G_p = NULL, G = NULL, R_p = NULL, S_p = NULL;
    Vec h_p = NULL, b_p = NULL, h = NULL, xtilde_p = NULL;

    PetscInt s;
    PetscInt nSplittings_iterations = 4;
    PetscMPIInt nprocs;
    PetscMPIInt rank_global;
    PetscInt ngrid_points_axis_x = 4;
    PetscInt ngrid_points_axis_y = 4;
    PetscMPIInt nBlocks;
    PetscMPIInt idx_b;
    PetscMPIInt rank_local_to_block;
    PetscInt ngrid_points;
    PetscInt ngrid_points_b;
    PetscMPIInt nprocs_b = 1;
    PetscScalar relative_tolerance = 1e-3;
    PetscScalar absolute_tolerance = 1e-6;
    PetscSubcomm sub_comm_context;
    MPI_Comm dcomm;
    MPI_Comm comm_of_block;

    IS is_jacobi_vec_parts = NULL;
    PetscInt n_outer_iterations = ZERO;
    PetscMPIInt idx_b_other;
    KSP inner_ksp_solver = NULL;

    PetscMPIInt vec_local_size = 0;

    PetscInt *vec_local_idx = NULL;
    PetscMPIInt Xi_size_p;
    PetscScalar *vector_to_insert_into_matrix_column = NULL;

    Vec local_rhs = NULL;

    Mat R = NULL;
    Mat S = NULL;
    PetscInt n_vectors_inserted = 0;

    PetscFunctionBeginUser;
    PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
    PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank_global));
    PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &nprocs));

    /* Getting applications arguments */

    PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &ngrid_points_axis_x, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &ngrid_points_axis_y, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-s", &s, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-ms", &nSplittings_iterations, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-npb", &nprocs_b, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-rtol", &relative_tolerance, NULL));

    PetscCall(computeDimensionRelatedVariables(nprocs, nprocs_b, rank_global,
                                               ngrid_points_axis_x, ngrid_points_axis_y, &nBlocks,
                                               &idx_b, &rank_local_to_block,
                                               &ngrid_points, &ngrid_points_b));
    PetscAssert((ngrid_points % nprocs == 0), PETSC_COMM_WORLD, PETSC_ERR_ARG_SIZ,
                "Number of grid points should be divisible by the number of procs \n Programm exit ...\n");

    /*subComms creation*/

    sub_comm_context = NULL;
    PetscCall(PetscCommDuplicate(PETSC_COMM_WORLD, &dcomm, NULL));
    PetscCall(PetscSubcommCreate(dcomm, &sub_comm_context));
    PetscCall(PetscSubcommSetNumber(sub_comm_context, nBlocks));
    PetscCall(PetscSubcommSetType(sub_comm_context, PETSC_SUBCOMM_CONTIGUOUS));
    comm_of_block = PetscSubcommChild(sub_comm_context);
    MPI_Comm comm_local_roots; // communicator only for local root procs
    int color = (rank_global == 0 || rank_global == nprocs_b) ? 0 : MPI_UNDEFINED;
    PetscCallMPI(MPI_Comm_split(MPI_COMM_WORLD, color, 0, &comm_local_roots));

    idx_b_other = (idx_b == ZERO) ? ONE : ZERO;
    IS is_cols_block_jacobi[nBlocks];
    Mat A_i_j[nBlocks];
    Vec B_b[nBlocks];
    Vec X_b[nBlocks];
    Vec X_b_old[nBlocks];
    VecScatter scatter_jacobi_vec_part_to_merged_vec[nBlocks];
    IS is_merged_vec[nBlocks];
    PetscScalar *persistent_sending_buffer = NULL;
    PetscScalar *persistent_receiving_buffer = NULL;
    MPI_Request sending_message_mpi_request = MPI_REQUEST_NULL;
    PetscMPIInt send_flag = ZERO;
    PetscMPIInt rcv_flag = ZERO;
    PetscInt message_received __attribute__((unused)) = 0;

    Vec alpha_p = NULL;
    PetscMPIInt message_source_p = (idx_b_other * nprocs_b) + rank_local_to_block;
    PetscMPIInt message_dest_p = (idx_b_other * nprocs_b) + rank_local_to_block;

    State state = NORMAL;
    PetscScalar *scalar_pointer_buffer = NULL;
    PetscInt splitting_iterations_count = 0;
    Vec vec_buffer;

    PetscCall(create_matrix_sparse(comm_of_block, &A_block_jacobi, ngrid_points / nBlocks, ngrid_points, MATMPIAIJ, 5, 5));
    PetscCall(poisson2DMatrix(&A_block_jacobi, ngrid_points_axis_x, ngrid_points_axis_y, idx_b, nBlocks));
    PetscCall(create_matrix_dense(comm_of_block, &R, ngrid_points / nBlocks, s, MATMPIDENSE));
    PetscCall(create_matrix_dense(comm_of_block, &S, ngrid_points / nBlocks, s, MATMPIDENSE));
    PetscCall(create_vector(comm_of_block, &X, ngrid_points, VECMPI));
    PetscCall(VecDuplicate(X, &B));
    PetscCall(VecDuplicate(X, &U));
    PetscCall(VecSet(U, ONE));
    for (PetscInt i = 0; i < nBlocks; i++)
    {
        PetscCall(create_vector(comm_of_block, &B_b[i], ngrid_points_b, VECMPI));
        PetscCall(create_vector(comm_of_block, &X_b[i], ngrid_points_b, VECMPI));
        PetscCall(create_vector(comm_of_block, &X_b_old[i], ngrid_points_b, VECMPI));
    }
    PetscCall(VecDuplicate(X_b[idx_b], &vec_buffer));

    PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, s, s, NULL, &G_p)); /* lda = m: contiguous */
    PetscCall(VecCreateSeq(PETSC_COMM_SELF, s, &h_p));
    PetscCall(VecCreateSeq(PETSC_COMM_SELF, s, &alpha_p));
    PetscCall(VecSet(alpha_p, 0.0));

    PetscCall(divideSubDomainIntoBlockMatrices(comm_of_block, A_block_jacobi, A_i_j,
                                               is_cols_block_jacobi, idx_b, nBlocks,
                                               rank_local_to_block, nprocs_b));

    PetscCall(ISCreateStride(comm_of_block, ngrid_points_b, ZERO, ONE, &is_jacobi_vec_parts));

    for (PetscMPIInt i = 0; i < nBlocks; i++)
    {
        PetscCall(ISCreateStride(comm_of_block, ngrid_points_b, (i * (ngrid_points_b)), ONE, &is_merged_vec[i]));
        PetscCall(VecScatterCreate(B_b[i], is_jacobi_vec_parts, B, is_merged_vec[i], &scatter_jacobi_vec_part_to_merged_vec[i]));
    }

    PetscCall(computeTheRightHandSide(comm_of_block, scatter_jacobi_vec_part_to_merged_vec,
                                      A_block_jacobi, B, B_b, U, idx_b,
                                      message_source_p, message_dest_p));
    PetscCall(VecDestroy(&U));

    char prefix[32];
    PetscCall(PetscSNPrintf(prefix, sizeof(prefix), "inner%" PetscInt_FMT "_", idx_b + 1));
    const char *ksp_prefix = prefix;

    PetscCall(initializeKSP(comm_of_block, &inner_ksp_solver, A_i_j[idx_b], idx_b, PETSC_FALSE, ksp_prefix));
    PetscCall(offloadJunk_00001(comm_of_block, idx_b, 2));

    PetscCall(VecGetLocalSize(X_b[idx_b], &vec_local_size));
    PetscCall(PetscCalloc1(vec_local_size, &scalar_pointer_buffer));
    PetscCall(PetscCalloc1(vec_local_size, &persistent_receiving_buffer));
    PetscCall(PetscCalloc1(vec_local_size, &persistent_sending_buffer));

    PetscCall(VecCreateSeq(PETSC_COMM_SELF, vec_local_size, &xtilde_p));

    PetscCall(VecDuplicate(B_b[idx_b], &local_rhs));
    PetscCall(VecGetLocalSize(X_b[idx_b], &Xi_size_p));

    PetscCall(PetscCalloc1(Xi_size_p, &vec_local_idx));
    for (PetscMPIInt i = 0; i < (Xi_size_p); i++)
    {
        vec_local_idx[i] = (rank_local_to_block * Xi_size_p) + i;
    }
    PetscCall(PetscCalloc1(Xi_size_p, &vector_to_insert_into_matrix_column));
    PetscInt nloc;
    PetscCall(VecGetLocalSize(B_b[idx_b], &nloc));
    PetscCall(VecCreateSeq(PETSC_COMM_SELF, nloc, &b_p));

    PetscScalar scalar_buffer = 0.0;
    PetscScalar B_norm2 = 0.0;
    PetscCall(VecNorm(B, NORM_2, &scalar_buffer));
    B_norm2 = scalar_buffer;
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "[Rank block %d]: Norm of B : %e \n", idx_b, scalar_buffer));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "[Rank block %d]: Norm of B * relative tolerance (%e): %e \n", idx_b, relative_tolerance, relative_tolerance * B_norm2));
    PetscCall(VecNorm(B_b[idx_b], NORM_2, &scalar_buffer));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "[Rank block %d] Norm of B_b[..]: %e \n", idx_b, scalar_buffer));

    PetscCall(PetscBarrier(NULL));
    double start_time, end_time;
    start_time = MPI_Wtime();

    do
    {
        for (PetscMPIInt i = 0; i < nBlocks; i++)
        {
            PetscCall(VecCopy(X_b[i], X_b_old[i]));
        }

        splitting_iterations_count = 0;
        n_vectors_inserted = 0;
        while (splitting_iterations_count < nSplittings_iterations)
        {
            // n_vectors_inserted = (n_vectors_inserted % s);
            PetscCall(updateLocalRHS(A_i_j[idx_b_other], X_b[idx_b_other], B_b[idx_b], local_rhs));
            PetscCall(inner_solver(comm_of_block, inner_ksp_solver, A_i_j, X_b, B_b, local_rhs, idx_b, NULL, n_outer_iterations));

            PetscCall(VecGetValues(X_b[idx_b], Xi_size_p, vec_local_idx, vector_to_insert_into_matrix_column));
            PetscCall(MatSetValuesLocal(S, Xi_size_p, vec_local_idx, ONE, &n_vectors_inserted, vector_to_insert_into_matrix_column, INSERT_VALUES));

            // PetscCall(comm_sync_send_and_receive(X_b, vec_local_size, message_dest_p, message_source_p, idx_b, idx_b_other));
            PetscCall(local_comm_async_test_and_send(comm_of_block, X_b, persistent_sending_buffer, &sending_message_mpi_request, vec_local_size, send_flag, message_dest_p, idx_b, NULL, NULL));
            PetscCall(local_comm_async_probe_and_receive(comm_of_block, X_b, persistent_receiving_buffer, vec_local_size, rcv_flag, message_source_p, idx_b_other, &message_received, NULL, NULL));

            PetscCall(VecZeroEntries(vec_buffer));
            PetscCall(MatMult(A_i_j[idx_b], X_b[idx_b], vec_buffer));
            PetscCall(MatMultAdd(A_i_j[idx_b_other], X_b[idx_b_other], vec_buffer, vec_buffer));
            PetscCall(VecGetValues(vec_buffer, Xi_size_p, vec_local_idx, vector_to_insert_into_matrix_column));
            PetscCall(MatSetValuesLocal(R, Xi_size_p, vec_local_idx, ONE, &n_vectors_inserted, vector_to_insert_into_matrix_column, INSERT_VALUES));

            n_vectors_inserted++;
            splitting_iterations_count++;
        }

        PetscCall(MatAssemblyBegin(R, MAT_FINAL_ASSEMBLY));
        PetscCall(MatAssemblyEnd(R, MAT_FINAL_ASSEMBLY));

        PetscCall(MatAssemblyBegin(S, MAT_FINAL_ASSEMBLY));
        PetscCall(MatAssemblyEnd(S, MAT_FINAL_ASSEMBLY));

        // Compute G_p = RTranspose_p * R_p  and h_p = RTranspose_p * b_p
        /*outer solving locally to each processor*/

        PetscCall(MatDenseGetLocalMatrix(R, &R_p));
        PetscCall(MatTransposeMatMult(R_p, R_p, MAT_REUSE_MATRIX, PETSC_DETERMINE, &G_p));
        PetscCall(VecGetLocalVector(B_b[idx_b], b_p));
        PetscCall(MatMultTranspose(R_p, b_p, h_p));

        PetscCall(AllreduceMatVec(&G, G_p, &h, h_p, &alpha_p));

        PetscCall(MatDenseGetLocalMatrix(S, &S_p));
        PetscCall(MatMult(S_p, alpha_p, xtilde_p));
        PetscCall(VecCopy(xtilde_p, X_b[idx_b]));

        PetscScalar norm = 0.0;
        PetscCall(ComputeResidualNorm2_v2(comm_of_block, R_p, b_p, alpha_p, &norm));
        PetscCall(printFinalResidualNorm(norm));

        PetscCall(local_comm_sync_send_and_receive(X_b, vec_local_size, message_dest_p, message_source_p, idx_b, idx_b_other));
        PetscCall(VecRestoreLocalVector(B_b[idx_b], b_p));

        if (norm <= PetscMax(absolute_tolerance, relative_tolerance * B_norm2))
        {
            state = FINISHED;
        }

        n_outer_iterations = n_outer_iterations + 1;
        PetscCall(MatDestroy(&G));
        PetscCall(VecDestroy(&h));

    } while (state != FINISHED);

    PetscCall(PetscBarrier(NULL));

    PetscCallMPI(MPI_Barrier(MPI_COMM_WORLD));
    end_time = MPI_Wtime();
    PetscCall(PetscBarrier(NULL));

    PetscCall(printElapsedTime(start_time, end_time));
    PetscCall(printTotalNumberOfIterations_2(comm_of_block, idx_b, n_outer_iterations, nSplittings_iterations));

    PetscScalar norm;
    PetscCall(VecGetLocalVector(B_b[idx_b], b_p));
    PetscCall(ComputeResidualNorm2_v2(comm_of_block, R_p, b_p, alpha_p, &norm));
    PetscCall(printFinalResidualNorm(norm));
    PetscCall(VecRestoreLocalVector(B_b[idx_b], b_p));

    PetscScalar error;
    PetscCall(computeError_v1(X_b, &error, nBlocks));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Erreur : %e \n", error));

    // END OF SOLVER  - FREE MEMORY

    PetscCall(PetscBarrier(NULL));
    PetscCall(comm_discard_pending_messages());
    if (sending_message_mpi_request != MPI_REQUEST_NULL)
    {
        PetscCallMPI(MPI_Cancel(&sending_message_mpi_request));
        PetscCallMPI(MPI_Request_free(&sending_message_mpi_request));
    }

    PetscFree(vec_local_idx);
    PetscFree(vector_to_insert_into_matrix_column);
    PetscCall(PetscFree(scalar_pointer_buffer));
    PetscCall(PetscFree(persistent_receiving_buffer));
    PetscCall(PetscFree(persistent_sending_buffer));

    for (PetscInt i = 0; i < nBlocks; i++)
        PetscCall(VecScatterDestroy(&scatter_jacobi_vec_part_to_merged_vec[i]));

    PetscCall(VecDestroy(&local_rhs));
    PetscCall(VecDestroy(&X));
    PetscCall(VecDestroy(&B));

    PetscCall(VecDestroy(&alpha_p));
    PetscCall(VecDestroy(&h_p));
    PetscCall(VecDestroy(&xtilde_p));
    PetscCall(VecDestroy(&b_p));
    PetscCall(VecDestroy(&vec_buffer));
    for (PetscInt i = 0; i < nBlocks; i++)
    {
        PetscCall(VecDestroy(&X_b[i]));
        PetscCall(VecDestroy(&X_b_old[i]));
        PetscCall(VecDestroy(&B_b[i]));
    }

    for (PetscInt i = 0; i < nBlocks; i++)
        PetscCall(MatDestroy(&A_i_j[i]));
    PetscCall(MatDestroy(&A_block_jacobi));
    PetscCall(MatDestroy(&S));
    PetscCall(MatDestroy(&R));
    PetscCall(MatDestroy(&G_p));

    PetscCall(KSPDestroy(&inner_ksp_solver));

    PetscCall(ISDestroy(&is_jacobi_vec_parts));
    for (PetscInt i = 0; i < nBlocks; i++)
    {
        PetscCall(ISDestroy(&is_cols_block_jacobi[i]));
        PetscCall(ISDestroy(&is_merged_vec[i]));
    }

    if (color != MPI_UNDEFINED)
    {
        PetscCallMPI(MPI_Comm_free(&comm_local_roots));
    }

    PetscCall(PetscSubcommDestroy(&sub_comm_context));
    PetscCall(PetscCommDestroy(&dcomm));
    PetscCall(PetscFinalize());
    return 0;
}

PetscErrorCode local_comm_async_probe_and_receive(MPI_Comm comm_jacobi_block, Vec *x_block_jacobi, PetscScalar *rcv_buffer, PetscMPIInt vec_local_size, PetscMPIInt rcv_data_flag, PetscMPIInt message_source, PetscMPIInt idx_non_current_block, PetscInt *message_received, PetscMPIInt *other_block_current_iteration, char **pack_buffer)
{
    PetscFunctionBeginUser;
    MPI_Status status;

    // ================================ IF YOU WANT SYNCHRONOUS MODE, UNCOMMENT BELOW =========================================
    // PetscCall(VecGetArray(x_block_jacobi[idx_non_current_block], &rcv_buffer));
    // PetscCallMPI(MPI_Recv(rcv_buffer, vec_local_size, MPIU_SCALAR, message_source, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &status));
    // PetscCall(VecRestoreArray(x_block_jacobi[idx_non_current_block], &rcv_buffer));

    // =========================================================================

    PetscCallMPI(MPI_Iprobe(message_source, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &rcv_data_flag, &status));
    if (rcv_data_flag)
    {
        PetscCall(VecGetArray(x_block_jacobi[idx_non_current_block], &rcv_buffer));
        do
        {
            PetscCallMPI(MPI_Recv(rcv_buffer, vec_local_size, MPIU_SCALAR, message_source, TAG_MULTISPLITTING_DATA, MPI_COMM_WORLD, &status));
            PetscCallMPI(MPI_Iprobe(message_source, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &rcv_data_flag, MPI_STATUS_IGNORE));
        } while (rcv_data_flag);

        PetscCall(VecRestoreArray(x_block_jacobi[idx_non_current_block], &rcv_buffer));
    }

    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode local_comm_async_test_and_send(MPI_Comm comm_jacobi_block, Vec *x_block_jacobi, PetscScalar *send_buffer, MPI_Request *send_data_request, PetscMPIInt vec_local_size, PetscMPIInt send_data_flag, PetscMPIInt message_dest, PetscMPIInt rank_jacobi_block, PetscMPIInt *current_number_of_iterations, char **pack_buffer)
{
    PetscFunctionBeginUser;
    PetscScalar *swap_buffer = NULL;

    if ((*send_data_request) != MPI_REQUEST_NULL)
        PetscCallMPI(MPI_Test(send_data_request, &send_data_flag, MPI_STATUS_IGNORE));
    else
        send_data_flag = 1;

    if (send_data_flag)
    {
        PetscCall(VecGetArray(x_block_jacobi[rank_jacobi_block], &swap_buffer));
        PetscCall(PetscArraycpy(send_buffer, swap_buffer, vec_local_size));
        PetscCall(VecRestoreArray(x_block_jacobi[rank_jacobi_block], &swap_buffer));
        PetscCallMPI(MPI_Isend(send_buffer, vec_local_size, MPIU_SCALAR, message_dest, TAG_MULTISPLITTING_DATA, MPI_COMM_WORLD, send_data_request));
    }

    PetscFunctionReturn(PETSC_SUCCESS);
}


PetscErrorCode local_comm_sync_send_and_receive(Vec *x_block_jacobi, PetscMPIInt vec_local_size, PetscMPIInt message_dest, PetscMPIInt message_source, PetscMPIInt rank_jacobi_block, PetscMPIInt idx_non_current_block)
{
    PetscFunctionBeginUser;
    const PetscScalar *send_multisplitting_data_buffer = NULL;
    PetscScalar *rcv_multisplitting_data_buffer = NULL;

    PetscCall(VecGetArrayRead(x_block_jacobi[rank_jacobi_block], &send_multisplitting_data_buffer));
    PetscCall(VecGetArrayWrite(x_block_jacobi[idx_non_current_block], &rcv_multisplitting_data_buffer));

    PetscCallMPI(MPI_Sendrecv(send_multisplitting_data_buffer, vec_local_size, MPIU_SCALAR, message_dest, (TAG_MINIMIZATION_DATA + rank_jacobi_block), rcv_multisplitting_data_buffer, vec_local_size, MPIU_SCALAR, message_source, (TAG_MINIMIZATION_DATA + idx_non_current_block), MPI_COMM_WORLD, MPI_STATUS_IGNORE));

    PetscCall(VecRestoreArrayRead(x_block_jacobi[rank_jacobi_block], &send_multisplitting_data_buffer));
    PetscCall(VecRestoreArrayWrite(x_block_jacobi[idx_non_current_block], &rcv_multisplitting_data_buffer));

    PetscFunctionReturn(PETSC_SUCCESS);
}

// PetscCall(computeFinalResidualNorm_v1(comm_of_block, comm_local_roots, A_i_j, X_b, B_b, local_residual, idx_b, rank_local_to_block, &norm, nBlocks));
// PetscCall(printFinalResidualNorm(norm));

//   PetscCall(PetscObjectSetName((PetscObject)B, "B"));
// PetscCall(PetscObjectSetName((PetscObject)X, "X"));
// PetscCall(PetscObjectSetName((PetscObject)X_b[idx_b], "X_b"));
// PetscCall(PetscObjectSetName((PetscObject)X_b_old[idx_b], "X_b_old1"));
// PetscCall(PetscObjectSetName((PetscObject)X_b_old[idx_b_other], "X_b_old2"));
// PetscCall(PetscObjectSetName((PetscObject)X_b[idx_b_other], "X_b_other"));
// PetscCall(PetscObjectSetName((PetscObject)U, "U"));
// PetscCall(PetscObjectSetName((PetscObject)B_b[idx_b], "B_b"));
// PetscCall(PetscObjectSetName((PetscObject)B_b[idx_b_other], "B_b_other"));
// PetscCall(PetscObjectSetName((PetscObject)local_rhs, "local_rhs"));
// PetscCall(PetscObjectSetName((PetscObject)vec_buffer, "vec_buffer"));

//   PetscCall(PetscObjectSetName((PetscObject)B, "B"));
//     PetscCall(PetscObjectSetName((PetscObject)X, "X"));
//     PetscCall(PetscObjectSetName((PetscObject)X_b[idx_b], "X_b"));
//     PetscCall(PetscObjectSetName((PetscObject)X_b_old[idx_b], "X_b_old1"));
//     PetscCall(PetscObjectSetName((PetscObject)X_b_old[idx_b_other], "X_b_old2"));
//     PetscCall(PetscObjectSetName((PetscObject)X_b[idx_b_other], "X_b_other"));
//     PetscCall(PetscObjectSetName((PetscObject)U, "U"));
//     PetscCall(PetscObjectSetName((PetscObject)B_b[idx_b], "B_b"));
//     PetscCall(PetscObjectSetName((PetscObject)B_b[idx_b_other], "B_b_other"));
//     PetscCall(PetscObjectSetName((PetscObject)local_residual, "local_residual"));
//     PetscCall(PetscObjectSetName((PetscObject)local_rhs, "local_rhs"));
//     PetscCall(PetscObjectSetName((PetscObject)vec_buffer, "vec_buffer"));