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

PetscErrorCode local_comm_async_probe_and_receive_prime(Vec *x_block_jacobi,
                                                        PetscScalar *rcv_buffer, PetscMPIInt vec_local_size, PetscMPIInt message_source,
                                                        PetscMPIInt idx_non_current_block, PetscInt *message_received, PetscMPIInt *other_block_current_iteration, char **pack_buffer,
                                                        Vec NewerDependencies_global, Vec LastIteration_global, const State state, const PetscInt PhaseTag,
                                                        VecScatter *scatter_ctx, Vec NewerDependencies_local, const PetscInt proc_local_rank, PetscMPIInt comm_tag);

PetscErrorCode local_comm_async_test_and_send_prime(PetscInt PhaseTag_param, PetscInt NumIteration_param, Vec *x_block_jacobi,
                                                    PetscScalar *send_buffer, MPI_Request *send_data_request, PetscMPIInt vec_local_size,
                                                    PetscMPIInt message_dest, PetscMPIInt rank_jacobi_block, char **pack_buffer, PetscMPIInt comm_tag);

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
    PetscCall(PetscOptionsGetReal(NULL, NULL, "-atol", &absolute_tolerance, NULL));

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
    PetscScalar *mini_persistent_sending_buffer = NULL;
    PetscScalar *mini_persistent_receiving_buffer = NULL;
    MPI_Request sending_message_mpi_request = MPI_REQUEST_NULL;
    // PetscMPIInt send_flag = ZERO;
    // PetscMPIInt rcv_flag = ZERO;
    PetscInt message_received __attribute__((unused)) = 0;

    Vec alpha_p = NULL;
    PetscMPIInt message_source_p = (idx_b_other * nprocs_b) + rank_local_to_block;
    PetscMPIInt message_dest_p = (idx_b_other * nprocs_b) + rank_local_to_block;

    PetscScalar *scalar_pointer_buffer = NULL;
    PetscInt splitting_iterations_count = 0;
    Vec vec_buffer;

    // =========================================================================
    //
    // =========================================================================

    PetscInt total_solver_iterations = ZERO;
    PetscCall(PetscBarrier(NULL));
    PetscInt inner_solver_iterations __attribute__((unused)) = ZERO;

    PetscMPIInt other_block_current_iteration __attribute__((unused)) = -1;
    PetscMPIInt current_number_of_iterations __attribute__((unused)) = -1;

    State state = NORMAL;
    Vec LastIteration_global = NULL;
    Vec NewerDependencies_global = NULL;
    Vec LastIteration_local = NULL;
    Vec NewerDependencies_local = NULL;
    Vec UNITARY_VECTOR = NULL;
    Vec NULL_VECTOR = NULL;

    PetscInt NbNeighbors = 0;
    PetscBool UnderThreashold = PETSC_FALSE;
    PetscInt NbDependencies = 0;
    PetscBool PseudoPeriodBegin = PETSC_FALSE;
    PetscBool PseudoPeriodEnd = PETSC_FALSE;
    PetscBool ElectedNode = PETSC_FALSE;
    PetscInt PhaseTag = 0;
    PetscBool ResponseSent = PETSC_FALSE;
    PetscBool LocalCV = PETSC_FALSE;
    PetscInt NbNotRecvd = 0;
    PetscBool PartialCVSent = PETSC_FALSE;
    PetscInt *Responses = NULL;
    PetscBool *ReceivedPartialCV = NULL;
    PetscInt *neighbors = NULL; /* array containing all the node neighbors */
    PetscInt *send_verdict_buffer = NULL;
    PetscInt *rcv_verdict_buffer = NULL;
    PetscInt *send_response_buffer = NULL;
    PetscInt *rcv_response_buffer = NULL;
    PetscInt *send_verification_buffer = NULL;
    PetscInt *rcv_verification_buffer = NULL;
    PetscInt *send_partialCV_buffer = NULL;
    PetscInt *rcv_partialCV_buffer = NULL;
    char *send_pack_buffer = NULL;
    char *rcv_pack_buffer = NULL;
    char *mini_send_pack_buffer = NULL;
    char *mini_rcv_pack_buffer = NULL;
    MPI_Request send_data_request = MPI_REQUEST_NULL;
    MPI_Request mini_send_data_request = MPI_REQUEST_NULL;
    MPI_Request send_verdict_request = MPI_REQUEST_NULL;
    MPI_Request send_response_request = MPI_REQUEST_NULL;
    MPI_Request send_verification_request = MPI_REQUEST_NULL;
    MPI_Request send_CV_request = MPI_REQUEST_NULL;
    PetscInt dependency_received = 0;
    PetscInt neighbor_current_iteration = 0;

    NbDependencies = nprocs / 2;
    PetscCall(create_vector(comm_of_block, &NewerDependencies_global, NbDependencies, VECMPI));
    PetscCall(VecSet(NewerDependencies_global, PETSC_FALSE)); // Meaning petsc_false
    PetscCall(create_vector(comm_of_block, &LastIteration_global, NbDependencies, VECMPI));
    PetscCall(VecSet(LastIteration_global, -1));

    VecScatter scatter_ctx;
    PetscCall(VecScatterCreateToZero(NewerDependencies_global, &scatter_ctx, &NewerDependencies_local));
    PetscCall(VecSet(NewerDependencies_local, PETSC_FALSE)); // Meaning petsc_false

    if (rank_local_to_block == 0)
    {

        NbNeighbors = 1;

        PetscCall(PetscCalloc1(NbNeighbors, &neighbors));
        PetscCall(PetscArrayfill_custom_int(neighbors, -11, NbNeighbors));

        PetscCall(PetscCalloc1(NbNeighbors, &Responses));
        PetscCall(PetscArrayfill_custom_int(Responses, RESPONSE_NEUTRAL, NbNeighbors));

        // PetscCall(create_vector(comm_jacobi_block, &NewerDependencies_local, NbDependencies, VECSEQ));
        // PetscCall(VecSet(NewerDependencies_local, PETSC_FALSE)); // Meaning petsc_false

        PetscCall(create_vector(PETSC_COMM_SELF, &UNITARY_VECTOR, NbDependencies, VECSEQ));
        PetscCall(VecSet(UNITARY_VECTOR, PETSC_TRUE)); // Meaning petsc_false

        PetscCall(create_vector(PETSC_COMM_SELF, &NULL_VECTOR, NbDependencies, VECSEQ));
        PetscCall(VecSet(NULL_VECTOR, PETSC_FALSE)); // Meaning petsc_false

        PetscCall(create_vector(PETSC_COMM_SELF, &LastIteration_local, NbDependencies, VECSEQ));
        PetscCall(VecSet(LastIteration_local, -1));

        PetscCall(PetscCalloc1(2, &send_verdict_buffer));
        PetscCall(PetscArrayfill_custom_int(send_verdict_buffer, 0, 2));

        PetscCall(PetscCalloc1(2, &rcv_verdict_buffer));
        PetscCall(PetscArrayfill_custom_int(rcv_verdict_buffer, 0, 2));

        PetscCall(PetscCalloc1(2, &send_response_buffer));
        PetscCall(PetscArrayfill_custom_int(send_response_buffer, 0, 2));

        PetscCall(PetscCalloc1(2, &rcv_response_buffer));
        PetscCall(PetscArrayfill_custom_int(rcv_response_buffer, 0, 2));

        PetscCall(PetscCalloc1(1, &send_verification_buffer));
        PetscCall(PetscArrayfill_custom_int(send_verification_buffer, 0, 1));

        PetscCall(PetscCalloc1(1, &rcv_verification_buffer));
        PetscCall(PetscArrayfill_custom_int(rcv_verification_buffer, 0, 1));

        PetscCall(PetscCalloc1(1, &send_partialCV_buffer));
        PetscCall(PetscArrayfill_custom_int(send_partialCV_buffer, 0, 1));

        PetscCall(PetscCalloc1(1, &rcv_partialCV_buffer));
        PetscCall(PetscArrayfill_custom_int(rcv_partialCV_buffer, 0, 1));

        PetscCall(PetscCalloc1(NbNeighbors, &ReceivedPartialCV));
        PetscCall(PetscArrayfill_custom_bool(ReceivedPartialCV, PETSC_FALSE, NbNeighbors));

        PetscCall(build_spanning_tree(idx_b, neighbors, &NbNeighbors, rank_local_to_block, nprocs_b));
        NbNotRecvd = NbNeighbors;

        PetscCall(initialize_state(ACTUAL_PARAMS_POINTERS));
        UnderThreashold = PETSC_FALSE;
        PhaseTag = 0;
    }

    PetscCall(PetscBarrier(NULL));

    // =========================================================================
    //
    // =========================================================================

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
    PetscCall(PetscCalloc1(vec_local_size, &mini_persistent_receiving_buffer));
    PetscCall(PetscCalloc1(vec_local_size, &mini_persistent_sending_buffer));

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

            /*Fully synchronous*/
            // PetscCall(comm_sync_send_and_receive(X_b, vec_local_size, message_dest_p, message_source_p, idx_b, idx_b_other));
            /*Partially synchronous*/
            // PetscCall(local_comm_async_test_and_send(comm_of_block, X_b, persistent_sending_buffer, &sending_message_mpi_request, vec_local_size, send_flag, message_dest_p, idx_b, NULL, NULL));
            // PetscCall(local_comm_async_probe_and_receive(comm_of_block, X_b, persistent_receiving_buffer, vec_local_size, rcv_flag, message_source_p, idx_b_other, &message_received, NULL, NULL));
            /*Asynchronous*/

            PetscCall(local_comm_async_test_and_send_prime(PhaseTag, total_solver_iterations, X_b, persistent_sending_buffer,
                                                           &send_data_request, vec_local_size, message_dest_p,
                                                           idx_b, &send_pack_buffer, TAG_MULTISPLITTING_DATA));

            PetscCall(local_comm_async_probe_and_receive_prime(X_b,
                                                               persistent_receiving_buffer, vec_local_size, message_source_p, idx_b_other,
                                                               &dependency_received, &neighbor_current_iteration,
                                                               &rcv_pack_buffer, NewerDependencies_global, LastIteration_global,
                                                               state, PhaseTag, &scatter_ctx, NewerDependencies_local, rank_local_to_block, TAG_MULTISPLITTING_DATA));

            PetscCall(VecZeroEntries(vec_buffer));
            PetscCall(MatMult(A_i_j[idx_b], X_b[idx_b], vec_buffer));
            PetscCall(MatMultAdd(A_i_j[idx_b_other], X_b[idx_b_other], vec_buffer, vec_buffer));
            PetscCall(VecGetValues(vec_buffer, Xi_size_p, vec_local_idx, vector_to_insert_into_matrix_column));
            PetscCall(MatSetValuesLocal(R, Xi_size_p, vec_local_idx, ONE, &n_vectors_inserted, vector_to_insert_into_matrix_column, INSERT_VALUES));

            total_solver_iterations++;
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

        /*TODO: there is a synchronization point here, a collective MPI_Allreduce*/
        PetscCall(AllreduceMatVec(&G, G_p, &h, h_p, &alpha_p));

        PetscCall(MatDenseGetLocalMatrix(S, &S_p));
        PetscCall(MatMult(S_p, alpha_p, xtilde_p));
        PetscCall(VecCopy(xtilde_p, X_b[idx_b]));

        PetscScalar norm = 0.0;
        PetscCall(ComputeResidualNorm2_v2(comm_of_block, R_p, b_p, alpha_p, &norm));
        PetscCall(printFinalResidualNorm(norm));

        // PetscCall(local_comm_sync_send_and_receive(X_b, vec_local_size, message_dest_p, message_source_p, idx_b, idx_b_other));
        // TODO: il faut un tag different pour la partie minimization
        PetscCall(local_comm_async_test_and_send_prime(PhaseTag, total_solver_iterations, X_b, mini_persistent_sending_buffer,
                                                       &mini_send_data_request, vec_local_size, message_dest_p,
                                                       idx_b, &mini_send_pack_buffer, TAG_MINIMIZATION_DATA));


        PetscCall(local_comm_async_probe_and_receive_prime(X_b,
                                                           mini_persistent_receiving_buffer, vec_local_size, message_source_p, idx_b_other,
                                                           &dependency_received, &neighbor_current_iteration,
                                                           &mini_rcv_pack_buffer, NewerDependencies_global, LastIteration_global,
                                                           state, PhaseTag, &scatter_ctx, NewerDependencies_local, rank_local_to_block, TAG_MINIMIZATION_DATA));
        PetscCall(VecRestoreLocalVector(B_b[idx_b], b_p));

        // =====================================================================
        //
        // =====================================================================
        // if (rank_local_to_block == 0)
        // {

        //     if (norm <= PetscMax(absolute_tolerance, relative_tolerance * B_norm2))
        //     {

        //         UnderThreashold = PETSC_TRUE;
        //     }
        //     else
        //     {
        //         UnderThreashold = PETSC_FALSE;
        //     }

        //     // Main convergence detection mechanism
        //     PetscCall(comm_async_convDetection_prime(ACTUAL_PARAMS_POINTERS));

        //     // local convergence
        //     PetscCall(receive_partial_CV(ACTUAL_PARAMS_POINTERS, rank_global));

        //     // receive verificication phase
        //     PetscCall(receive_verification(ACTUAL_PARAMS_POINTERS));

        //     // response after verificiation
        //     PetscCall(receive_response(ACTUAL_PARAMS_POINTERS));

        //     // receive final verdict
        //     PetscCall(receive_verdict(ACTUAL_PARAMS_POINTERS));
        // }

        // PetscCallMPI(MPI_Bcast(&state, 1, MPIU_INT, LOCAL_ROOT_NODE, comm_of_block));
        // PetscCallMPI(MPI_Bcast(&PhaseTag, 1, MPIU_INT, LOCAL_ROOT_NODE, comm_of_block));

        // =====================================================================
        //
        // =====================================================================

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

    // =============================================================================
    //
    // =============================================================================

    if (send_verdict_request != MPI_REQUEST_NULL)
    {

        PetscCallMPI(MPI_Cancel(&send_verdict_request));
        PetscCallMPI(MPI_Request_free(&send_verdict_request));
    }

    if (send_response_request != MPI_REQUEST_NULL)
    {
        PetscCallMPI(MPI_Cancel(&send_response_request));
        PetscCallMPI(MPI_Request_free(&send_response_request));
    }

    if (send_verification_request != MPI_REQUEST_NULL)
    {
        PetscCallMPI(MPI_Cancel(&send_verification_request));
        PetscCallMPI(MPI_Request_free(&send_verification_request));
    }

    if (send_CV_request != MPI_REQUEST_NULL)
    {
        PetscCallMPI(MPI_Cancel(&send_CV_request));
        PetscCallMPI(MPI_Request_free(&send_CV_request));
    }

    if (send_data_request != MPI_REQUEST_NULL)
    {
        PetscCallMPI(MPI_Cancel(&send_data_request));
        PetscCallMPI(MPI_Request_free(&send_data_request));
    }

    if (mini_send_data_request != MPI_REQUEST_NULL)
    {
        PetscCallMPI(MPI_Cancel(&mini_send_data_request));
        PetscCallMPI(MPI_Request_free(&mini_send_data_request));
    }

    PetscCall(PetscBarrier(NULL));

    for (PetscInt i = 0; i < nBlocks; i++)
    {
        PetscCall(VecScatterDestroy(&scatter_jacobi_vec_part_to_merged_vec[i]));
    }

    PetscCall(VecScatterDestroy(&scatter_ctx));
    PetscCall(VecDestroy(&LastIteration_global));
    PetscCall(VecDestroy(&NewerDependencies_global));
    PetscCall(VecDestroy(&NewerDependencies_local));
    PetscCall(VecDestroy(&LastIteration_local));
    PetscCall(VecDestroy(&UNITARY_VECTOR));
    PetscCall(VecDestroy(&NULL_VECTOR));

    PetscCall(PetscFree(Responses));
    PetscCall(PetscFree(ReceivedPartialCV));
    PetscCall(PetscFree(neighbors));
    PetscCall(PetscFree(send_verdict_buffer));
    PetscCall(PetscFree(rcv_verdict_buffer));
    PetscCall(PetscFree(send_response_buffer));
    PetscCall(PetscFree(rcv_response_buffer));

    PetscCall(PetscFree(send_verification_buffer));
    PetscCall(PetscFree(rcv_verification_buffer));

    PetscCall(PetscFree(send_partialCV_buffer));
    PetscCall(PetscFree(rcv_partialCV_buffer));
    PetscCall(PetscFree(send_pack_buffer));
    PetscCall(PetscFree(mini_send_pack_buffer));
    PetscCall(PetscFree(rcv_pack_buffer));
    PetscCall(PetscFree(mini_rcv_pack_buffer));

    PetscCall(PetscFree(neighbors));
    // PetscCall(VecDestroy(&local_iterates_difference));
    // PetscCall(VecDestroy(&local_right_side_vector));
    // PetscCall(VecDestroy(&x_part_minimized_prev_iterate));
    // PetscCall(VecDestroy(&local_residual));
    // PetscCall(VecDestroy(&mat_mult_vec_result));

    // =========================================================================
    //
    // =========================================================================
    PetscFree(vec_local_idx);
    PetscFree(vector_to_insert_into_matrix_column);
    PetscCall(PetscFree(scalar_pointer_buffer));
    PetscCall(PetscFree(persistent_receiving_buffer));
    PetscCall(PetscFree(persistent_sending_buffer));
    PetscCall(PetscFree(mini_persistent_receiving_buffer));
    PetscCall(PetscFree(mini_persistent_sending_buffer));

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

// .............................................................................
//
// .............................................................................
PetscErrorCode local_comm_async_test_and_send_prime(PetscInt PhaseTag_param, PetscInt NumIteration_param, Vec *x_block_jacobi,
                                                    PetscScalar *send_buffer, MPI_Request *send_data_request, PetscMPIInt vec_local_size,
                                                    PetscMPIInt message_dest, PetscMPIInt rank_jacobi_block, char **pack_buffer, PetscMPIInt comm_tag)
{
    PetscFunctionBeginUser;

    PetscMPIInt position = 0;
    PetscMPIInt flag = 1;
    const PetscScalar *temp_buffer = NULL;

    if ((*send_data_request) != MPI_REQUEST_NULL)
        PetscCallMPI(MPI_Test(send_data_request, &flag, MPI_STATUS_IGNORE));

    flag = 1; // FIXME:
    if (flag)
    {
        PetscCall(VecGetArrayRead(x_block_jacobi[rank_jacobi_block], &temp_buffer));
        PetscCall(PetscArraycpy(send_buffer, temp_buffer, vec_local_size));
        PetscCall(VecRestoreArrayRead(x_block_jacobi[rank_jacobi_block], &temp_buffer));
        PetscCall(pack_computed_data_dependency(&PhaseTag_param, &NumIteration_param, vec_local_size, send_buffer, pack_buffer, &position));
        PetscCallMPI(MPI_Isend((*pack_buffer), position, MPI_PACKED, message_dest, comm_tag, MPI_COMM_WORLD, send_data_request));
    }

    PetscFunctionReturn(PETSC_SUCCESS);
}

// .............................................................................
//
// .............................................................................
PetscErrorCode local_comm_async_probe_and_receive_prime(Vec *x_block_jacobi,
                                                        PetscScalar *rcv_buffer, PetscMPIInt vec_local_size, PetscMPIInt message_source,
                                                        PetscMPIInt idx_non_current_block, PetscInt *message_received, PetscMPIInt *other_block_current_iteration, char **pack_buffer,
                                                        Vec NewerDependencies_global, Vec LastIteration_global, const State state, const PetscInt PhaseTag,
                                                        VecScatter *scatter_ctx, Vec NewerDependencies_local, const PetscInt proc_local_rank, PetscMPIInt comm_tag)
{
    PetscFunctionBeginUser;
    MPI_Status status;
    PetscMPIInt rcv_data_flag = 1;
    PetscInt pack_buffer_size;
    PetscInt SrcPhaseTag = -1;
    PetscInt SrcCurrentIteration = -1;
    PetscBool RcvMessage = PETSC_FALSE;

    // PetscCallMPI(MPI_Iprobe(message_source, (comm_tag), MPI_COMM_WORLD, &rcv_data_flag, &status));
    rcv_data_flag = 1;        // FIXME:
    pack_buffer_size = 65544; // FIXME:
    if (rcv_data_flag)
    {
        // PetscCallMPI(MPI_Get_count(&status, MPI_PACKED, &pack_buffer_size));
        // PetscCall(PetscPrintf(MPI_COMM_WORLD, "count is equal %d \n", pack_buffer_size));
        if ((*pack_buffer) == NULL)
        {
            PetscCall(PetscCalloc1(pack_buffer_size, &(*pack_buffer)));
        }

        do
        {
            PetscCallMPI(MPI_Recv((*pack_buffer), pack_buffer_size, MPI_PACKED, message_source, comm_tag, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
            PetscCallMPI(MPI_Iprobe(message_source, comm_tag, MPI_COMM_WORLD, &rcv_data_flag, MPI_STATUS_IGNORE));
        } while (rcv_data_flag);

        RcvMessage = PETSC_TRUE;
    }

    if (RcvMessage == PETSC_TRUE)
    {

        PetscScalar *tmp_buffer = NULL;
        PetscCall(PetscCalloc1(vec_local_size, &tmp_buffer));
        PetscCall(unpack_computed_data_dependency(&SrcPhaseTag, &SrcCurrentIteration, vec_local_size, tmp_buffer, pack_buffer, pack_buffer_size));
        PetscBool copy_data_dependency = PETSC_FALSE;
        PetscCall(receive_data_dependency(NewerDependencies_global, proc_local_rank, LastIteration_global, state, PhaseTag, SrcPhaseTag, SrcCurrentIteration, &copy_data_dependency));

        copy_data_dependency = PETSC_TRUE ;//FIXME:
        if (copy_data_dependency == PETSC_TRUE)
        {
            PetscCall(VecGetArrayWrite(x_block_jacobi[idx_non_current_block], &rcv_buffer));
            PetscCall(PetscArraycpy(rcv_buffer, tmp_buffer, vec_local_size));
            PetscCall(VecRestoreArrayWrite(x_block_jacobi[idx_non_current_block], &rcv_buffer));
        }
        PetscCall(PetscFree(tmp_buffer));
    }

    PetscCall(VecAssemblyBegin(LastIteration_global));
    PetscCall(VecAssemblyEnd(LastIteration_global));

    PetscCall(VecAssemblyBegin(NewerDependencies_global));
    PetscCall(VecAssemblyEnd(NewerDependencies_global));

    PetscCall(VecScatterBegin((*scatter_ctx), NewerDependencies_global, NewerDependencies_local, INSERT_VALUES, SCATTER_FORWARD));
    PetscCall(VecScatterEnd((*scatter_ctx), NewerDependencies_global, NewerDependencies_local, INSERT_VALUES, SCATTER_FORWARD));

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