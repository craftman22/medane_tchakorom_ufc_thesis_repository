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

PetscErrorCode local_comm_async_probe_and_receive(MPI_Comm comm_of_block, Vec *X_b, PetscScalar *rcv_buffer, PetscMPIInt vec_local_size, PetscMPIInt rcv_data_flag, PetscMPIInt message_source_p, PetscMPIInt idx_b_other, PetscInt *message_received, PetscMPIInt *other_block_current_iteration, char **pack_buffer);
PetscErrorCode local_comm_async_test_and_send(MPI_Comm comm_of_block, Vec *X_b, PetscScalar *send_buffer, PetscScalar *temp_buffer, MPI_Request *send_data_request, PetscMPIInt vec_local_size, PetscMPIInt send_data_flag, PetscMPIInt message_dest_p, PetscMPIInt idx_b, PetscMPIInt *current_number_of_iterations, char **pack_buffer);

int main(int argc, char **argv)
{

    Mat A_block_jacobi = NULL;
    Vec x = NULL; // vector of unknows
    Vec b = NULL; // right hand side vector
    Vec u = NULL;

    Mat G_p = NULL, G = NULL, R_p = NULL, S_p = NULL;
    Vec h_p = NULL, b_p = NULL, h = NULL, xtilde_p __attribute__((unused)) = NULL;
    // PetscScalar *G_entries = NULL, *G_p_entries = NULL, *h_p_entries = NULL, *h_entries = NULL;

    PetscInt s;
    PetscInt m_splittings_iterations = 4;
    PetscMPIInt nprocs;
    PetscMPIInt rank_global;
    PetscInt n_mesh_lines = 4;
    PetscInt n_mesh_columns = 4;
    PetscMPIInt nBlocks;
    PetscMPIInt idx_b;
    PetscMPIInt rank_local_to_block;
    PetscInt n_mesh_points;
    PetscInt jacobi_block_size;
    PetscMPIInt nprocs_per_block = 1;
    PetscScalar relative_tolerance = 1e-3;
    PetscScalar absolute_tolerance = 1e-100;
    PetscSubcomm sub_comm_context;
    MPI_Comm dcomm;
    MPI_Comm comm_of_block;

    IS is_jacobi_vec_parts = NULL;
    PetscInt number_of_iterations = ZERO;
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

    PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &n_mesh_lines, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n_mesh_columns, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-s", &s, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-ms", &m_splittings_iterations, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-npb", &nprocs_per_block, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-rtol", &relative_tolerance, NULL));

    PetscCall(computeDimensionRelatedVariables(nprocs, nprocs_per_block, rank_global,
                                               n_mesh_lines, n_mesh_columns, &nBlocks,
                                               &idx_b, &rank_local_to_block,
                                               &n_mesh_points, &jacobi_block_size));
    PetscAssert((n_mesh_points % nprocs == 0), PETSC_COMM_WORLD, PETSC_ERR_ARG_SIZ,
                "Number of grid points should be divisible by the number of procs \n Programm exit ...\n");

    /*subComms creation*/

    sub_comm_context = NULL;
    PetscCall(PetscCommDuplicate(PETSC_COMM_WORLD, &dcomm, NULL));
    PetscCall(PetscSubcommCreate(dcomm, &sub_comm_context));
    PetscCall(PetscSubcommSetNumber(sub_comm_context, nBlocks));
    PetscCall(PetscSubcommSetType(sub_comm_context, PETSC_SUBCOMM_CONTIGUOUS));
    comm_of_block = PetscSubcommChild(sub_comm_context);
    MPI_Comm comm_local_roots; // communicator only for local root procs
    int color = (rank_global == 0 || rank_global == nprocs_per_block) ? 0 : MPI_UNDEFINED;
    PetscCallMPI(MPI_Comm_split(MPI_COMM_WORLD, color, 0, &comm_local_roots));

    idx_b_other = (idx_b == ZERO) ? ONE : ZERO;
    IS is_cols_block_jacobi[nBlocks];
    Mat A_i_j[nBlocks];
    Vec B_b[nBlocks];
    Vec X_b[nBlocks];
    Vec X_b_old[nBlocks];
    VecScatter scatter_jacobi_vec_part_to_merged_vec[nBlocks];
    IS is_merged_vec[nBlocks];

    Vec alpha_p = NULL;
    PetscMPIInt message_source_p = (idx_b_other * nprocs_per_block) + rank_local_to_block;
    PetscMPIInt message_dest_p = (idx_b_other * nprocs_per_block) + rank_local_to_block;
    PetscMPIInt other_block_current_iteration __attribute__((unused)) = -1;
    PetscMPIInt current_number_of_iterations __attribute__((unused)) = -1;

    // =============================================================================
    //
    // =============================================================================

    State state = NORMAL;
    PetscScalar *temp_buffer = NULL;
    PetscInt message_received __attribute__((unused)) = 0;
    PetscInt splitting_iterations_count = 0;
    Vec vec_buffer;

    // ============================================================================
    //
    // ============================================================================

    for (PetscInt i = 0; i < nBlocks; i++)
    {
        PetscCall(create_vector(comm_of_block, &B_b[i], jacobi_block_size, VECMPI));
        PetscCall(create_vector(comm_of_block, &X_b[i], jacobi_block_size, VECMPI));
        PetscCall(create_vector(comm_of_block, &X_b_old[i], jacobi_block_size, VECMPI));
    }

    PetscCall(create_matrix_sparse(comm_of_block, &A_block_jacobi, n_mesh_points / nBlocks, n_mesh_points, MATMPIAIJ, 5, 5));
    PetscCall(poisson2DMatrix(&A_block_jacobi, n_mesh_lines, n_mesh_columns, idx_b, nBlocks));

    PetscCall(VecDuplicate(X_b[idx_b], &vec_buffer));

    PetscCall(create_matrix_dense(comm_of_block, &R, n_mesh_points / nBlocks, s, MATMPIDENSE));
    PetscCall(create_matrix_dense(comm_of_block, &S, n_mesh_points / nBlocks, s, MATMPIDENSE));
    PetscCall(create_vector(comm_of_block, &x, n_mesh_points, VECMPI));

    PetscCall(VecDuplicate(x, &b));
    PetscCall(VecDuplicate(x, &u));
    PetscCall(VecSet(u, ONE));

    PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, s, s, NULL, &G_p)); /* lda = m: contiguous */
    PetscCall(VecCreateSeq(PETSC_COMM_SELF, s, &h_p));
    PetscCall(VecCreateSeq(PETSC_COMM_SELF, s, &alpha_p));
    PetscCall(VecSet(alpha_p, 0.0));

    PetscCall(divideSubDomainIntoBlockMatrices(comm_of_block, A_block_jacobi, A_i_j,
                                               is_cols_block_jacobi, idx_b, nBlocks,
                                               rank_local_to_block, nprocs_per_block));

    PetscCall(ISCreateStride(comm_of_block, jacobi_block_size, ZERO, ONE, &is_jacobi_vec_parts));

    for (PetscMPIInt i = 0; i < nBlocks; i++)
    {
        PetscCall(ISCreateStride(comm_of_block, jacobi_block_size, (i * (jacobi_block_size)), ONE, &is_merged_vec[i]));
        PetscCall(VecScatterCreate(B_b[i], is_jacobi_vec_parts, b, is_merged_vec[i], &scatter_jacobi_vec_part_to_merged_vec[i]));
    }

    PetscCall(computeTheRightHandSideWithInitialGuess(comm_of_block, scatter_jacobi_vec_part_to_merged_vec,
                                                      A_block_jacobi, b, B_b, u, idx_b,
                                                      message_source_p, message_dest_p));

    const char *ksp_prefix;
    const char *pc_prefix;
    if (idx_b == 0)
    {
        ksp_prefix = "inner1_";
        pc_prefix = "inner1_";
    }

    if (idx_b == 1)
    {
        ksp_prefix = "inner2_";
        pc_prefix = "inner2_";
    }

    PetscCall(initializeKSP(comm_of_block, &inner_ksp_solver, A_i_j[idx_b], idx_b, PETSC_FALSE, ksp_prefix, pc_prefix));
    PetscCall(offloadJunk_00001(comm_of_block, idx_b, 2));

    PetscCall(VecGetLocalSize(X_b[idx_b], &vec_local_size));
    PetscCall(PetscCalloc1(vec_local_size, &temp_buffer));

    PetscCall(VecCreateSeq(PETSC_COMM_SELF, vec_local_size, &xtilde_p));

    PetscCall(VecDuplicate(B_b[idx_b], &local_rhs));
    PetscCall(VecGetLocalSize(X_b[idx_b], &Xi_size_p));

    PetscCall(PetscCalloc1(Xi_size_p, &vec_local_idx));
    for (PetscMPIInt i = 0; i < (Xi_size_p); i++)
    {
        vec_local_idx[i] = (rank_local_to_block * Xi_size_p) + i;
    }
    PetscCall(PetscCalloc1(Xi_size_p, &vector_to_insert_into_matrix_column));

    Vec local_residual = NULL;
    PetscScalar local_norm_0 = 0.0;
    PetscScalar global_norm_0 = 0.0;
    PetscCall(VecDuplicate(X_b[idx_b_other], &local_residual));
    PetscCall(MatResidual(A_block_jacobi, B_b[idx_b], x, local_residual));
    PetscCall(VecNorm(local_residual, NORM_2, &local_norm_0));

    PetscCall(PetscPrintf(comm_of_block, "Rank block %d [local] b norm : %e \n", idx_b, local_norm_0));

    // PetscCall(computeFinalResidualNorm(comm_of_block, comm_local_roots, A_block_jacobi, x, B_b, local_residual, idx_b, rank_local_to_block, &global_norm_0));
    PetscCall(PetscPrintf(comm_of_block, "Rank block %d [global] b norm : %e \n", idx_b, global_norm_0));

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
        while (splitting_iterations_count < m_splittings_iterations)
        {

            // n_vectors_inserted = (n_vectors_inserted % s);
            PetscCall(updateLocalRHS(A_i_j[idx_b_other], X_b[idx_b_other], B_b[idx_b], local_rhs));
            PetscCall(inner_solver(comm_of_block, inner_ksp_solver, A_i_j, X_b, B_b, local_rhs, idx_b, NULL, number_of_iterations));

            PetscCall(VecGetValues(X_b[idx_b], Xi_size_p, vec_local_idx, vector_to_insert_into_matrix_column));
            PetscCall(MatSetValuesLocal(S, Xi_size_p, vec_local_idx, ONE, &n_vectors_inserted, vector_to_insert_into_matrix_column, INSERT_VALUES));

            PetscCall(comm_sync_send_and_receive(X_b, vec_local_size, message_dest_p, message_source_p, idx_b, idx_b_other));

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

        PetscInt nloc;
        PetscCall(VecGetLocalSize(B_b[idx_b], &nloc));
        PetscCall(VecCreateSeq(PETSC_COMM_SELF, nloc, &b_p));
        PetscCall(MatDenseGetLocalMatrix(R, &R_p));
        PetscCall(MatTransposeMatMult(R_p, R_p, MAT_REUSE_MATRIX, PETSC_DETERMINE, &G_p));
        PetscCall(VecGetLocalVector(B_b[idx_b], b_p));
        PetscCall(MatMultTranspose(R_p, b_p, h_p));
        PetscCall(VecRestoreLocalVector(B_b[idx_b], b_p));

        PetscCall(AllreduceMatVec(&G, G_p, &h, h_p, &alpha_p));

        PetscCall(MatDenseGetLocalMatrix(S, &S_p));
        PetscCall(MatMult(S_p, alpha_p, xtilde_p));
        PetscCall(VecCopy(xtilde_p, X_b[idx_b]));

        PetscCall(MatDestroy(&G)); /* destroy order does not matter; */
        PetscCall(VecDestroy(&h));
        PetscCall(VecDestroy(&b_p));

        PetscCall(comm_sync_send_and_receive(X_b, vec_local_size, message_dest_p, message_source_p, idx_b, idx_b_other));

        PetscScalar norm;
        PetscCall(computeFinalResidualNorm_v1(comm_of_block, comm_local_roots, A_i_j, X_b, B_b, local_residual, idx_b, rank_local_to_block, &norm, nBlocks));
        PetscCall(printFinalResidualNorm(norm));
        if (norm <= PetscMax(absolute_tolerance, relative_tolerance))
        {
            state = FINISHED;
        }

        number_of_iterations = number_of_iterations + 1;

    } while (state != FINISHED);

    PetscCall(PetscBarrier(NULL));

    PetscCallMPI(MPI_Barrier(MPI_COMM_WORLD));
    end_time = MPI_Wtime();
    PetscCall(PetscBarrier(NULL));

    PetscCall(printElapsedTime(start_time, end_time));
    PetscCall(printTotalNumberOfIterations_2(comm_of_block, idx_b, number_of_iterations, m_splittings_iterations));

    PetscCall(comm_sync_send_and_receive_final(X_b, vec_local_size, message_dest_p, message_source_p, idx_b, idx_b_other));

    PetscCall(VecScatterBegin(scatter_jacobi_vec_part_to_merged_vec[idx_b], X_b[idx_b], x, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(scatter_jacobi_vec_part_to_merged_vec[idx_b], X_b[idx_b], x, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterBegin(scatter_jacobi_vec_part_to_merged_vec[idx_b_other], X_b[idx_b_other], x, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(scatter_jacobi_vec_part_to_merged_vec[idx_b_other], X_b[idx_b_other], x, INSERT_VALUES, SCATTER_FORWARD));

    PetscScalar norm;
    PetscCall(computeFinalResidualNorm(comm_of_block, comm_local_roots, A_block_jacobi, x, B_b, local_residual, idx_b, rank_local_to_block, &norm));
    PetscCall(printFinalResidualNorm(norm));

    PetscScalar error;
    PetscCall(computeError(x, u, &error));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Erreur : %e \n", error));

    // END OF PROGRAM  - FREE MEMORY


    PetscCall(PetscBarrier(NULL));

    PetscFree(vec_local_idx);
    PetscFree(vector_to_insert_into_matrix_column);
    PetscCall(PetscFree(temp_buffer));

    for (PetscInt i = 0; i < nBlocks; i++)
        PetscCall(VecScatterDestroy(&scatter_jacobi_vec_part_to_merged_vec[i]));

    PetscCall(VecDestroy(&local_rhs));
    PetscCall(VecDestroy(&local_residual));
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&b));
    PetscCall(VecDestroy(&u));
    PetscCall(VecDestroy(&alpha_p));
    PetscCall(VecDestroy(&h_p));
    PetscCall(VecDestroy(&xtilde_p));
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

PetscErrorCode local_comm_async_probe_and_receive(MPI_Comm comm_of_block, Vec *X_b, PetscScalar *rcv_buffer, PetscMPIInt vec_local_size, PetscMPIInt rcv_data_flag, PetscMPIInt message_source_p, PetscMPIInt idx_b_other, PetscInt *message_received, PetscMPIInt *other_block_current_iteration, char **pack_buffer)
{
    PetscFunctionBeginUser;
    MPI_Status status;

    // =========================================================================
    PetscCall(VecGetArray(X_b[idx_b_other], &rcv_buffer));
    PetscCallMPI(MPI_Recv(rcv_buffer, vec_local_size, MPIU_SCALAR, message_source_p, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &status));
    PetscCall(VecRestoreArray(X_b[idx_b_other], &rcv_buffer));

    // =========================================================================

    // PetscCallMPI(MPI_Iprobe(message_source_p, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &rcv_data_flag, &status));
    // if (rcv_data_flag)
    // {
    //     PetscCall(VecGetArray(X_b[idx_b_other], &rcv_buffer));
    //     do
    //     {
    //         PetscCallMPI(MPI_Recv(rcv_buffer, vec_local_size, MPIU_SCALAR, message_source_p, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &status));
    //         PetscCallMPI(MPI_Iprobe(message_source_p, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &rcv_data_flag, MPI_STATUS_IGNORE));
    //     } while (rcv_data_flag);

    //     PetscCall(VecRestoreArray(X_b[idx_b_other], &rcv_buffer));
    // }

    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode local_comm_async_test_and_send(MPI_Comm comm_of_block, Vec *X_b, PetscScalar *send_buffer, PetscScalar *temp_buffer, MPI_Request *send_data_request, PetscMPIInt vec_local_size, PetscMPIInt send_data_flag, PetscMPIInt message_dest_p, PetscMPIInt rank_jacobi_block, PetscMPIInt *current_number_of_iterations, char **pack_buffer)
{
    PetscFunctionBeginUser;

    if ((*send_data_request) != MPI_REQUEST_NULL)
        PetscCallMPI(MPI_Test(send_data_request, &send_data_flag, MPI_STATUS_IGNORE));
    else
        send_data_flag = 1;

    if (send_data_flag)
    {
        PetscCall(VecGetArray(X_b[rank_jacobi_block], &temp_buffer));
        PetscCall(PetscArraycpy(send_buffer, temp_buffer, vec_local_size));
        PetscCall(VecRestoreArray(X_b[rank_jacobi_block], &temp_buffer));
        PetscCallMPI(MPI_Isend(send_buffer, vec_local_size, MPIU_SCALAR, message_dest_p, TAG_MULTISPLITTING_DATA, MPI_COMM_WORLD, send_data_request));
    }

    PetscFunctionReturn(PETSC_SUCCESS);
}

//   PetscCall(PetscObjectSetName((PetscObject)b, "b"));
//     PetscCall(PetscObjectSetName((PetscObject)x, "x"));
//     PetscCall(PetscObjectSetName((PetscObject)X_b[idx_b], "X_b"));
//     PetscCall(PetscObjectSetName((PetscObject)X_b_old[idx_b], "X_b_old1"));
//     PetscCall(PetscObjectSetName((PetscObject)X_b_old[idx_b_other], "X_b_old2"));
//     PetscCall(PetscObjectSetName((PetscObject)X_b[idx_b_other], "X_b_other"));
//     PetscCall(PetscObjectSetName((PetscObject)u, "u"));
//     PetscCall(PetscObjectSetName((PetscObject)B_b[idx_b], "B_b"));
//     PetscCall(PetscObjectSetName((PetscObject)B_b[idx_b_other], "B_b_other"));
//     PetscCall(PetscObjectSetName((PetscObject)local_residual, "local_residual"));
//     PetscCall(PetscObjectSetName((PetscObject)local_rhs, "local_rhs"));
//     PetscCall(PetscObjectSetName((PetscObject)vec_buffer, "vec_buffer"));