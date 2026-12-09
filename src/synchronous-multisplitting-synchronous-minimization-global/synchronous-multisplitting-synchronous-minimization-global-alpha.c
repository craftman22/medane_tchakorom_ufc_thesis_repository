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
PetscErrorCode local_comm_async_test_and_send(MPI_Comm comm_jacobi_block, Vec *x_block_jacobi, PetscScalar *send_buffer, PetscScalar *temp_buffer, MPI_Request *send_data_request, PetscMPIInt vec_local_size, PetscMPIInt send_data_flag, PetscMPIInt message_dest, PetscMPIInt rank_jacobi_block, PetscMPIInt *current_number_of_iterations, char **pack_buffer);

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
    PetscMPIInt proc_global_rank;
    PetscInt n_mesh_lines = 4;
    PetscInt n_mesh_columns = 4;
    PetscMPIInt njacobi_blocks;
    PetscMPIInt rank_jacobi_block;
    PetscMPIInt proc_local_rank;
    PetscInt n_mesh_points;
    PetscInt jacobi_block_size;
    PetscMPIInt nprocs_per_jacobi_block = 1;
    PetscScalar relative_tolerance = 1e-3;
    PetscScalar absolute_tolerance = 1e-100;
    PetscSubcomm sub_comm_context;
    MPI_Comm dcomm;
    MPI_Comm comm_jacobi_block;

    IS is_jacobi_vec_parts;
    PetscInt number_of_iterations = ZERO;
    PetscMPIInt idx_non_current_block;
    PetscScalar approximation_residual_infinity_norm = PETSC_MAX_REAL;
    KSP inner_ksp = NULL;
    // KSP outer_ksp = NULL;
    PetscMPIInt vec_local_size = 0;
    // PetscScalar *send_multisplitting_data_buffer = NULL;
    // PetscScalar *rcv_multisplitting_data_buffer = NULL;
    // PetscScalar *temp_multisplitting_data_buffer = NULL;

    MPI_Request send_multisplitting_data_request = MPI_REQUEST_NULL;

    PetscMPIInt send_multisplitting_data_flag __attribute__((unused)) = 0;
    PetscMPIInt rcv_multisplitting_data_flag __attribute__((unused)) = 0;

    PetscInt *vec_local_idx = NULL;
    PetscMPIInt x_local_size;
    PetscMPIInt x_part_local_size;
    PetscScalar *vector_to_insert_into_matrix_column;

    Vec local_right_side_vector = NULL;
    Vec mat_mult_vec_result = NULL;

    // MPI_Request send_signal_request = MPI_REQUEST_NULL;
    // MPI_Status status;
    // Minimization variables

    Mat R = NULL;
    Mat S = NULL;
    PetscInt n_vectors_inserted = 0;
    Vec x_part_minimized_prev_iterate = NULL;
    Vec local_iterates_difference = NULL;

    PetscFunctionBeginUser;
    PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
    PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &proc_global_rank));
    PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &nprocs));

    // Getting applications arguments
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &n_mesh_lines, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n_mesh_columns, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-s", &s, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-ms", &m_splittings_iterations, NULL));
    PetscCall(PetscOptionsGetInt(NULL, NULL, "-npb", &nprocs_per_jacobi_block, NULL));
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-rtol", &relative_tolerance, NULL));

    PetscCall(computeDimensionRelatedVariables(nprocs, nprocs_per_jacobi_block, proc_global_rank, n_mesh_lines, n_mesh_columns, &njacobi_blocks, &rank_jacobi_block, &proc_local_rank, &n_mesh_points, &jacobi_block_size));

    PetscAssert((n_mesh_points % nprocs == 0), PETSC_COMM_WORLD, PETSC_ERR_ARG_SIZ, "Number of grid points should be divisible by the number of procs \n Programm exit ...\n");
    // Creating the sub communicator for each jacobi block
    sub_comm_context = NULL;
    PetscCall(PetscCommDuplicate(PETSC_COMM_WORLD, &dcomm, NULL));
    PetscCall(PetscSubcommCreate(dcomm, &sub_comm_context));
    PetscCall(PetscSubcommSetNumber(sub_comm_context, njacobi_blocks));
    PetscCall(PetscSubcommSetType(sub_comm_context, PETSC_SUBCOMM_CONTIGUOUS));
    comm_jacobi_block = PetscSubcommChild(sub_comm_context);

    MPI_Comm comm_local_roots; // communicator only for local root procs
    int color = (proc_global_rank == 0 || proc_global_rank == nprocs_per_jacobi_block) ? 0 : MPI_UNDEFINED;
    PetscCallMPI(MPI_Comm_split(MPI_COMM_WORLD, color, 0, &comm_local_roots));

    idx_non_current_block = (rank_jacobi_block == ZERO) ? ONE : ZERO;
    IS is_cols_block_jacobi[njacobi_blocks];
    Mat A_block_jacobi_subMat[njacobi_blocks];
    Vec b_block_jacobi[njacobi_blocks];
    Vec x_block_jacobi[njacobi_blocks];
    Vec x_part_minimized_prev_iteration[njacobi_blocks];
    VecScatter scatter_jacobi_vec_part_to_merged_vec[njacobi_blocks];
    IS is_merged_vec[njacobi_blocks];
    Mat R_transpose_R = NULL;
    Vec vec_R_transpose_times_b = NULL;
    Vec alpha = NULL;
    PetscMPIInt message_source = (idx_non_current_block * nprocs_per_jacobi_block) + proc_local_rank;
    PetscMPIInt message_dest = (idx_non_current_block * nprocs_per_jacobi_block) + proc_local_rank;

    // Vec approximation_residual_iter_zero __attribute__((unused)) = NULL;
    // Vec x_block_jacobi_iter_zero = NULL;
    // PetscInt message_received __attribute__((unused)) = 0;
    // PetscInt message_received_plus_inner_iterations_happened __attribute__((unused)) = 0;
    // PetscInt last_message_received_iter_number __attribute__((unused)) = 0;
    PetscInt inner_solver_iterations __attribute__((unused)) = ZERO;

    PetscMPIInt other_block_current_iteration __attribute__((unused)) = -1;
    PetscMPIInt current_number_of_iterations __attribute__((unused)) = -1;

    // =============================================================================
    //
    // =============================================================================

    State state = NORMAL;
    char *send_pack_buffer = NULL;
    char *rcv_pack_buffer = NULL;
    MPI_Request send_data_request = MPI_REQUEST_NULL;
    PetscScalar *send_buffer = NULL;
    PetscScalar *rcv_buffer = NULL;
    PetscScalar *temp_buffer = NULL;
    // PetscMPIInt send_data_flag = ZERO;
    // PetscMPIInt rcv_data_flag = ZERO;
    PetscInt message_received __attribute__((unused)) = 0;

    // ============================================================================
    //
    // ============================================================================

    for (PetscInt i = 0; i < njacobi_blocks; i++)
    {
        PetscCall(create_vector(comm_jacobi_block, &b_block_jacobi[i], jacobi_block_size, VECMPI));
        PetscCall(create_vector(comm_jacobi_block, &x_block_jacobi[i], jacobi_block_size, VECMPI));
        PetscCall(create_vector(comm_jacobi_block, &x_part_minimized_prev_iteration[i], jacobi_block_size, VECMPI));
    }

    PetscCall(create_matrix_sparse(comm_jacobi_block, &A_block_jacobi, n_mesh_points / njacobi_blocks, n_mesh_points, MATMPIAIJ, 5, 5));
    PetscCall(poisson2DMatrix(&A_block_jacobi, n_mesh_lines, n_mesh_columns, rank_jacobi_block, njacobi_blocks));

    /* Nouvelles variables*/
    PetscInt splitting_iterations_count = 0;
    Vec vec_buffer;
    PetscScalar scalar_buffer = 0;
    PetscCall(VecDuplicate(x_block_jacobi[rank_jacobi_block], &vec_buffer));
    /**/

    PetscCall(create_matrix_dense(comm_jacobi_block, &R, n_mesh_points / njacobi_blocks, s, MATMPIDENSE));
    PetscCall(MatZeroEntries(R));
    PetscCall(MatAssemblyBegin(R, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(R, MAT_FINAL_ASSEMBLY));

    PetscCall(create_matrix_dense(comm_jacobi_block, &S, n_mesh_points / njacobi_blocks, s, MATMPIDENSE));
    PetscCall(MatZeroEntries(S));
    PetscCall(MatAssemblyBegin(S, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(S, MAT_FINAL_ASSEMBLY));

    PetscCall(create_matrix_dense(comm_jacobi_block, &R_transpose_R, s, s, MATMPIDENSE));
    PetscCall(MatZeroEntries(R_transpose_R));
    PetscCall(MatAssemblyBegin(R_transpose_R, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(R_transpose_R, MAT_FINAL_ASSEMBLY));

    PetscCall(create_vector(comm_jacobi_block, &vec_R_transpose_times_b, s, VECMPI));
    // PetscCall(create_vector(comm_jacobi_block, &alpha, s, VECMPI));
    PetscCall(create_vector(comm_jacobi_block, &x, n_mesh_points, VECMPI));

    // PetscCall(VecSet(alpha, 0.0));

    PetscCall(VecDuplicate(x, &b));
    PetscCall(VecDuplicate(x, &u));
    PetscCall(VecSet(u, ONE));

    PetscCall(MatCreateSeqDense(PETSC_COMM_SELF, s, s, NULL, &G_p)); /* lda = m: contiguous */
    PetscCall(VecCreateSeq(PETSC_COMM_SELF, s, &h_p));
    PetscCall(VecCreateSeq(PETSC_COMM_SELF, s, &alpha));

    PetscCall(divideSubDomainIntoBlockMatrices(comm_jacobi_block, A_block_jacobi, A_block_jacobi_subMat, is_cols_block_jacobi, rank_jacobi_block, njacobi_blocks, proc_local_rank, nprocs_per_jacobi_block));

    // creation of a scatter context to manage data transfert between complete b or x , and their part x_block_jacobi[..] and b_block_jacobi[...]

    PetscCall(ISCreateStride(comm_jacobi_block, jacobi_block_size, ZERO, ONE, &is_jacobi_vec_parts));

    for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
    {
        PetscCall(ISCreateStride(comm_jacobi_block, jacobi_block_size, (i * (jacobi_block_size)), ONE, &is_merged_vec[i]));
        PetscCall(VecScatterCreate(b_block_jacobi[i], is_jacobi_vec_parts, b, is_merged_vec[i], &scatter_jacobi_vec_part_to_merged_vec[i]));
    }

    PetscCall(computeTheRightHandSideWithInitialGuess(comm_jacobi_block, scatter_jacobi_vec_part_to_merged_vec, A_block_jacobi, b, b_block_jacobi, u, rank_jacobi_block, message_source, message_dest));

    // PetscCall(initializeKSP(comm_jacobi_block, &inner_ksp, A_block_jacobi_subMat[rank_jacobi_block], rank_jacobi_block, PETSC_FALSE, INNER_KSP_PREFIX, INNER_PC_PREFIX));
    // PetscCall(initializeKSP(comm_jacobi_block, &outer_ksp, NULL, rank_jacobi_block, PETSC_TRUE, OUTER_KSP_PREFIX, OUTER_PC_PREFIX));
    const char *ksp_prefix;
    const char *pc_prefix;
    if (rank_jacobi_block == 0)
    {
        ksp_prefix = "inner1_";
        pc_prefix = "inner1_";
    }

    if (rank_jacobi_block == 1)
    {
        ksp_prefix = "inner2_";
        pc_prefix = "inner2_";
    }

    PetscCall(initializeKSP(comm_jacobi_block, &inner_ksp, A_block_jacobi_subMat[rank_jacobi_block], rank_jacobi_block, PETSC_FALSE, ksp_prefix, pc_prefix));

    // if (rank_jacobi_block == 0)
    // {
    //     ksp_prefix = "outer1_";
    //     pc_prefix = "outer1_";
    // }

    // if (rank_jacobi_block == 1)
    // {
    //     ksp_prefix = "outer2_";
    //     pc_prefix = "outer2_";
    // }
    // PetscCall(initializeKSP(comm_jacobi_block, &outer_ksp, R, rank_jacobi_block, PETSC_TRUE, ksp_prefix, pc_prefix));
    PetscCall(offloadJunk_00001(comm_jacobi_block, rank_jacobi_block, 2));

    PetscCall(VecGetLocalSize(x_block_jacobi[rank_jacobi_block], &vec_local_size));
    PetscCall(PetscCalloc1(vec_local_size, &send_buffer));
    PetscCall(PetscCalloc1(vec_local_size, &rcv_buffer));
    PetscCall(PetscCalloc1(vec_local_size, &temp_buffer));

    PetscCall(VecCreateSeq(PETSC_COMM_SELF, vec_local_size, &xtilde_p));
    PetscCall(VecDuplicate(x_block_jacobi[rank_jacobi_block], &x_part_minimized_prev_iterate));
    PetscCall(VecDuplicate(x_block_jacobi[rank_jacobi_block], &local_iterates_difference));

    // PetscCall(VecDuplicate(x_block_jacobi[rank_jacobi_block], &x_block_jacobi_iter_zero));
    // PetscCall(VecCopy(x_block_jacobi[rank_jacobi_block], x_block_jacobi_iter_zero));
    // PetscCall(VecDuplicate(x_block_jacobi[rank_jacobi_block], &approximation_residual_iter_zero));

    PetscCall(VecDuplicate(b_block_jacobi[rank_jacobi_block], &local_right_side_vector));
    PetscCall(VecDuplicate(b_block_jacobi[rank_jacobi_block], &mat_mult_vec_result));

    PetscCall(VecGetLocalSize(x, &x_local_size));
    PetscCall(VecGetLocalSize(x_block_jacobi[rank_jacobi_block], &x_part_local_size));

    PetscCall(PetscCalloc1(x_part_local_size, &vec_local_idx));
    for (PetscMPIInt i = 0; i < (x_part_local_size); i++)
    {
        vec_local_idx[i] = (proc_local_rank * x_part_local_size) + i;
    }
    PetscCall(PetscCalloc1(x_part_local_size, &vector_to_insert_into_matrix_column));

    Vec local_residual = NULL;
    PetscCall(VecDuplicate(x_block_jacobi[idx_non_current_block], &local_residual));
    // PetscScalar local_norm = PETSC_MAX_REAL;
    PetscScalar local_norm_0 = 0.0;
    PetscCall(MatResidual(A_block_jacobi, b_block_jacobi[rank_jacobi_block], x, local_residual));
    PetscCall(VecNorm(local_residual, NORM_2, &local_norm_0));
    // PetscCall(updateLocalRHS(A_block_jacobi_subMat[idx_non_current_block], x_block_jacobi[idx_non_current_block], b_block_jacobi[rank_jacobi_block], local_right_side_vector));
    // PetscCall(MatResidual(A_block_jacobi_subMat[rank_jacobi_block], local_right_side_vector, x_block_jacobi[rank_jacobi_block], local_residual)); // r_i = b_i - (A_i * x_i)
    // PetscCall(VecNorm(local_residual, NORM_2, &local_norm_0));

    PetscCall(PetscPrintf(comm_jacobi_block, "Rank block %d [local] b norm : %e \n", rank_jacobi_block, local_norm_0));

    PetscScalar global_norm_0 = 0.0;
    PetscCall(computeFinalResidualNorm(comm_jacobi_block, comm_local_roots, A_block_jacobi, x, b_block_jacobi, local_residual, rank_jacobi_block, proc_local_rank, &global_norm_0));
    PetscCall(PetscPrintf(comm_jacobi_block, "Rank block %d [global] b norm : %e \n", rank_jacobi_block, global_norm_0));

    PetscLogEvent USER_EVENT;
    PetscCall(PetscLogEventRegister("outer_solve", 0, &USER_EVENT));

    PetscCall(PetscBarrier(NULL));
    double start_time, end_time;
    start_time = MPI_Wtime();

    do
    {
        for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
        {
            PetscCall(VecCopy(x_block_jacobi[i], x_part_minimized_prev_iteration[i]));
        }

        splitting_iterations_count = 0;
        n_vectors_inserted = 0;
        while (splitting_iterations_count < m_splittings_iterations)
        {

            // n_vectors_inserted = (n_vectors_inserted % s);
            PetscCall(updateLocalRHS(A_block_jacobi_subMat[idx_non_current_block], x_block_jacobi[idx_non_current_block], b_block_jacobi[rank_jacobi_block], local_right_side_vector));
            PetscCall(inner_solver(comm_jacobi_block, inner_ksp, A_block_jacobi_subMat, x_block_jacobi, b_block_jacobi, local_right_side_vector, rank_jacobi_block, NULL, number_of_iterations));

            /*deplacer ceci avant l'echange de données*/
            PetscCall(VecGetValues(x_block_jacobi[rank_jacobi_block], x_part_local_size, vec_local_idx, vector_to_insert_into_matrix_column));
            PetscCall(MatSetValuesLocal(S, x_part_local_size, vec_local_idx, ONE, &n_vectors_inserted, vector_to_insert_into_matrix_column, INSERT_VALUES));

            PetscCall(comm_sync_send_and_receive(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));

            /*remplir ici les colonnes de R de sorte que la taille de R soit n x s (attention, nous avons une nouvelle definition du s)*/
            PetscCall(VecZeroEntries(vec_buffer));
            PetscCall(MatMult(A_block_jacobi_subMat[rank_jacobi_block], x_block_jacobi[rank_jacobi_block], vec_buffer));
            PetscCall(MatMultAdd(A_block_jacobi_subMat[idx_non_current_block], x_block_jacobi[idx_non_current_block], vec_buffer, vec_buffer));
            PetscCall(VecGetValues(vec_buffer, x_part_local_size, vec_local_idx, vector_to_insert_into_matrix_column));
            PetscCall(MatSetValuesLocal(R, x_part_local_size, vec_local_idx, ONE, &n_vectors_inserted, vector_to_insert_into_matrix_column, INSERT_VALUES));

            n_vectors_inserted++;
            splitting_iterations_count++;
        }

        PetscCall(MatAssemblyBegin(R, MAT_FINAL_ASSEMBLY));
        PetscCall(MatAssemblyEnd(R, MAT_FINAL_ASSEMBLY));

        PetscCall(MatAssemblyBegin(S, MAT_FINAL_ASSEMBLY));
        PetscCall(MatAssemblyEnd(S, MAT_FINAL_ASSEMBLY));

        // PetscCall(PetscLogStagePop()); // XXX: profiling

        // XXX: profiling
        // PetscCall(PetscLogStagePush(outer_solver_stage));
        // XXX: profiling

        // Compute G_p = RTranspose_p * R_p  and h_p = RTranspose_p * b_p
        /*outer solving locally to each processor*/
        {
            PetscInt nloc;
            PetscCall(VecGetLocalSize(b_block_jacobi[rank_jacobi_block], &nloc));
            PetscCall(VecCreateSeq(PETSC_COMM_SELF, nloc, &b_p));
            PetscCall(MatDenseGetLocalMatrix(R, &R_p));
            PetscCall(MatTransposeMatMult(R_p, R_p, MAT_REUSE_MATRIX, PETSC_DETERMINE, &G_p));
            PetscCall(VecGetLocalVector(b_block_jacobi[rank_jacobi_block], b_p));
            PetscCall(MatMultTranspose(R_p, b_p, h_p));
            PetscCall(VecRestoreLocalVector(b_block_jacobi[rank_jacobi_block], b_p));
            PetscCall(AllreduceMatVec(&G, G_p, &h, h_p, &alpha));

            PetscCall(MatDenseGetLocalMatrix(S, &S_p));
            PetscCall(MatMult(S_p, alpha, xtilde_p));
            PetscCall(VecCopy(xtilde_p, x_block_jacobi[rank_jacobi_block]));
            PetscCall(comm_sync_send_and_receive(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));

            PetscCall(MatDestroy(&G)); /* destroy order does not matter; */
            PetscCall(VecDestroy(&h));
            PetscCall(VecDestroy(&b_p));
        }

        // PetscCall(outer_solver_lsqr(comm_jacobi_block, outer_ksp, vec_buffer, R, S, alpha, b_block_jacobi[rank_jacobi_block], rank_jacobi_block, number_of_iterations));
        // PetscCall(outer_solver(comm_jacobi_block, outer_ksp, vec_buffer, R, S, R_transpose_R, vec_R_transpose_times_b, alpha, b_block_jacobi[rank_jacobi_block], rank_jacobi_block, s, number_of_iterations));
        // PetscCall(outer_solver_cgne(comm_jacobi_block,outer_ksp,vec_buffer,R,S,alpha,b_block_jacobi[rank_jacobi_block],rank_jacobi_block,number_of_iterations));
        // PetscCall(VecCopy(vec_buffer, x_block_jacobi[rank_jacobi_block])); // Mise à jour du vecteur solution local
        // PetscCall(comm_sync_send_and_receive(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));

        // scalar_buffer = 0;
        // approximation_residual_infinity_norm = ZERO;
        // for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
        // {
        //     PetscCall(VecWAXPY(vec_buffer, -1.0, x_part_minimized_prev_iteration[i], x_block_jacobi[i]));
        //     PetscCall(VecNorm(vec_buffer, NORM_INFINITY, &scalar_buffer));
        //     if (approximation_residual_infinity_norm < scalar_buffer)
        //     {
        //         approximation_residual_infinity_norm = scalar_buffer;
        //     }
        // }

        // PetscCall(printResidualNorm(comm_jacobi_block, rank_jacobi_block, approximation_residual_infinity_norm, number_of_iterations));

        PetscScalar norm;
        PetscCall(computeFinalResidualNorm_v1(comm_jacobi_block, comm_local_roots, A_block_jacobi_subMat, x_block_jacobi, b_block_jacobi, local_residual, rank_jacobi_block, proc_local_rank, &norm, njacobi_blocks));
        PetscCall(printFinalResidualNorm(norm));
        if (norm <= PetscMax(absolute_tolerance, relative_tolerance))
        {
            state = FINISHED;
        }

        // if (approximation_residual_infinity_norm <= PetscMax(absolute_tolerance, relative_tolerance))
        // {
        //     state = FINISHED;
        // }

        number_of_iterations = number_of_iterations + 1;
        // PetscCall(PetscPrintf(PETSC_COMM_WORLD, "hello world 2\n"));PetscCall(PetscSleep(10000));
        // PetscCall(PetscSleep(10000));
    } while (state != FINISHED);

    PetscCall(PetscBarrier(NULL));

    PetscCallMPI(MPI_Barrier(MPI_COMM_WORLD));
    end_time = MPI_Wtime();
    PetscCall(PetscBarrier(NULL));

    PetscCall(printElapsedTime(start_time, end_time));
    PetscCall(printTotalNumberOfIterations_2(comm_jacobi_block, rank_jacobi_block, number_of_iterations, m_splittings_iterations));

    PetscCall(comm_sync_send_and_receive_final(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));

    PetscCall(VecScatterBegin(scatter_jacobi_vec_part_to_merged_vec[rank_jacobi_block], x_block_jacobi[rank_jacobi_block], x, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(scatter_jacobi_vec_part_to_merged_vec[rank_jacobi_block], x_block_jacobi[rank_jacobi_block], x, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterBegin(scatter_jacobi_vec_part_to_merged_vec[idx_non_current_block], x_block_jacobi[idx_non_current_block], x, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd(scatter_jacobi_vec_part_to_merged_vec[idx_non_current_block], x_block_jacobi[idx_non_current_block], x, INSERT_VALUES, SCATTER_FORWARD));

    PetscScalar norm;
    PetscCall(computeFinalResidualNorm(comm_jacobi_block, comm_local_roots, A_block_jacobi, x, b_block_jacobi, local_residual, rank_jacobi_block, proc_local_rank, &norm));
    PetscCall(printFinalResidualNorm(norm));

    PetscScalar error;
    PetscCall(computeError(x, u, &error));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Erreur : %e \n", error));

    // END OF PROGRAM  - FREE MEMORY
    // Discard any pending message
    PetscCall(comm_discard_pending_messages());

    if (send_multisplitting_data_request != MPI_REQUEST_NULL)
    {
        PetscCallMPI(MPI_Cancel(&send_multisplitting_data_request));
        PetscCallMPI(MPI_Request_free(&send_multisplitting_data_request));
    }

    if (send_data_request != MPI_REQUEST_NULL)
    {
        PetscCallMPI(MPI_Cancel(&send_data_request));
        PetscCallMPI(MPI_Request_free(&send_data_request));
    }

    PetscCall(PetscBarrier(NULL));

    for (PetscInt i = 0; i < njacobi_blocks; i++)
    {
        PetscCall(ISDestroy(&is_cols_block_jacobi[i]));
        PetscCall(VecDestroy(&x_block_jacobi[i]));
        PetscCall(VecDestroy(&b_block_jacobi[i]));
        PetscCall(MatDestroy(&A_block_jacobi_subMat[i]));
        PetscCall(VecScatterDestroy(&scatter_jacobi_vec_part_to_merged_vec[i]));
        PetscCall(ISDestroy(&is_merged_vec[i]));
    }

    PetscCall(PetscFree(send_pack_buffer));
    PetscCall(PetscFree(rcv_pack_buffer));

    PetscCall(PetscFree(rcv_buffer));
    PetscCall(PetscFree(send_buffer));

    PetscFree(vec_local_idx);
    PetscFree(vector_to_insert_into_matrix_column);
    PetscCall(PetscFree(rcv_buffer));
    PetscCall(PetscFree(send_buffer));
    PetscCall(PetscFree(temp_buffer));
    PetscCall(VecDestroy(&local_iterates_difference));
    PetscCall(VecDestroy(&local_right_side_vector));
    PetscCall(VecDestroy(&x_part_minimized_prev_iterate));
    PetscCall(VecDestroy(&local_residual));
    PetscCall(VecDestroy(&mat_mult_vec_result));
    PetscCall(ISDestroy(&is_jacobi_vec_parts));
    PetscCall(VecDestroy(&x));
    PetscCall(VecDestroy(&b));
    PetscCall(VecDestroy(&u));
    PetscCall(MatDestroy(&A_block_jacobi));
    PetscCall(MatDestroy(&S));
    PetscCall(MatDestroy(&R));

    PetscCall(KSPDestroy(&inner_ksp));
    PetscCall(MatDestroy(&R_transpose_R));
    PetscCall(MatDestroy(&G_p));
    PetscCall(MatDestroy(&G));
    PetscCall(MatDestroy(&R_p));
    PetscCall(MatDestroy(&S_p));
    PetscCall(VecDestroy(&vec_R_transpose_times_b));
    PetscCall(VecDestroy(&alpha));
    PetscCall(VecDestroy(&h_p));
    PetscCall(VecDestroy(&h));
    PetscCall(VecDestroy(&xtilde_p));

    // PetscCall(KSPDestroy(&outer_ksp));

    PetscCall(PetscSubcommDestroy(&sub_comm_context));
    PetscCall(PetscCommDestroy(&dcomm));
    PetscCall(PetscFinalize());
    return 0;
}

PetscErrorCode local_comm_async_probe_and_receive(MPI_Comm comm_jacobi_block, Vec *x_block_jacobi, PetscScalar *rcv_buffer, PetscMPIInt vec_local_size, PetscMPIInt rcv_data_flag, PetscMPIInt message_source, PetscMPIInt idx_non_current_block, PetscInt *message_received, PetscMPIInt *other_block_current_iteration, char **pack_buffer)
{
    PetscFunctionBeginUser;
    MPI_Status status;

    // =========================================================================
    PetscCall(VecGetArray(x_block_jacobi[idx_non_current_block], &rcv_buffer));
    PetscCallMPI(MPI_Recv(rcv_buffer, vec_local_size, MPIU_SCALAR, message_source, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &status));
    PetscCall(VecRestoreArray(x_block_jacobi[idx_non_current_block], &rcv_buffer));

    // =========================================================================

    // PetscCallMPI(MPI_Iprobe(message_source, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &rcv_data_flag, &status));
    // if (rcv_data_flag)
    // {
    //     PetscCall(VecGetArray(x_block_jacobi[idx_non_current_block], &rcv_buffer));
    //     do
    //     {
    //         PetscCallMPI(MPI_Recv(rcv_buffer, vec_local_size, MPIU_SCALAR, message_source, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &status));
    //         PetscCallMPI(MPI_Iprobe(message_source, (TAG_MULTISPLITTING_DATA), MPI_COMM_WORLD, &rcv_data_flag, MPI_STATUS_IGNORE));
    //     } while (rcv_data_flag);

    //     PetscCall(VecRestoreArray(x_block_jacobi[idx_non_current_block], &rcv_buffer));
    // }

    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode local_comm_async_test_and_send(MPI_Comm comm_jacobi_block, Vec *x_block_jacobi, PetscScalar *send_buffer, PetscScalar *temp_buffer, MPI_Request *send_data_request, PetscMPIInt vec_local_size, PetscMPIInt send_data_flag, PetscMPIInt message_dest, PetscMPIInt rank_jacobi_block, PetscMPIInt *current_number_of_iterations, char **pack_buffer)
{
    PetscFunctionBeginUser;

    if ((*send_data_request) != MPI_REQUEST_NULL)
        PetscCallMPI(MPI_Test(send_data_request, &send_data_flag, MPI_STATUS_IGNORE));
    else
        send_data_flag = 1;

    if (send_data_flag)
    {
        PetscCall(VecGetArray(x_block_jacobi[rank_jacobi_block], &temp_buffer));
        PetscCall(PetscArraycpy(send_buffer, temp_buffer, vec_local_size));
        PetscCall(VecRestoreArray(x_block_jacobi[rank_jacobi_block], &temp_buffer));
        PetscCallMPI(MPI_Isend(send_buffer, vec_local_size, MPIU_SCALAR, message_dest, TAG_MULTISPLITTING_DATA, MPI_COMM_WORLD, send_data_request));
    }

    PetscFunctionReturn(PETSC_SUCCESS);
}
