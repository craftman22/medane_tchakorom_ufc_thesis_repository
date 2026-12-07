#include <petscts.h>
#include "petscdm.h"
#include "petscdmlabel.h"
#include "petscds.h"
#include "petscdmda.h"
#include "constants.h"
#include "comm.h"
#include "utils.h"
#include "petscdraw.h"
#include "petscviewer.h"

// #ifdef VERSION_1_0

int main(int argc, char **argv)
{

  Mat A_block_jacobi = NULL;
  Vec x = NULL; // vector of unknows
  Vec b = NULL; // right hand side vector
  Vec u = NULL;
  PetscInt s;
  PetscInt m_splittings_iterations = 4;
  PetscInt nprocs;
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
  // PetscMPIInt send_signal = NO_SIGNAL;
  // PetscMPIInt rcv_signal = NO_SIGNAL;

  IS is_jacobi_vec_parts;
  PetscInt number_of_iterations = ZERO;
  PetscMPIInt idx_non_current_block;
  // PetscScalar local_iterates_difference_norm_inf = PETSC_MAX_REAL;
  // PetscScalar current_iterate_norm_inf = PETSC_MAX_REAL;
  PetscScalar approximation_residual_infinity_norm = PETSC_MAX_REAL;
  KSP inner_ksp = NULL;
  KSP outer_ksp = NULL;
  PetscMPIInt vec_local_size = ZERO;

  PetscInt *vec_local_idx = NULL;
  PetscMPIInt x_local_size;
  PetscMPIInt x_part_local_size;
  PetscScalar *vector_to_insert_into_matrix_column;
  Vec local_right_side_vector = NULL;
  // Vec mat_mult_vec_result = NULL;

  // Minimization variables

  Mat R = NULL;
  Mat S = NULL;
  PetscInt n_vectors_inserted = ZERO;
  // Vec x_part_minimized_prev_iterate = NULL;
  // Vec local_iterates_difference = NULL;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &proc_global_rank));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &nprocs));

  PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &n_mesh_lines, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n_mesh_columns, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-s", &s, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-ms", &m_splittings_iterations, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-npb", &nprocs_per_jacobi_block, NULL));
  PetscCall(PetscOptionsGetReal(NULL, NULL, "-rtol", &relative_tolerance, NULL));

  // XXX: profiling
  PetscLogStage loading_stage;
  PetscCall(PetscLogStageRegister("Loading stage", &loading_stage));
  PetscLogStage inner_solver_stage;
  PetscLogStage outer_solver_stage;
  PetscLogStage last_stage;
  PetscCall(PetscLogStageRegister("I_Solver stage", &inner_solver_stage));
  PetscCall(PetscLogStageRegister("O_Solver stage", &outer_solver_stage));
  PetscCall(PetscLogStageRegister("Last stage", &last_stage));
  PetscCall(PetscLogStagePush(loading_stage)); // XXX: profiling
  // XXX: profiling

  PetscCall(computeDimensionRelatedVariables(nprocs, nprocs_per_jacobi_block, proc_global_rank, n_mesh_lines, n_mesh_columns, &njacobi_blocks, &rank_jacobi_block, &proc_local_rank, &n_mesh_points, &jacobi_block_size));
  PetscAssert((n_mesh_points % nprocs == 0), PETSC_COMM_WORLD, PETSC_ERR_ARG_SIZ, "Number of grid points should be divisible by the number of procs \n Programm exit ...\n");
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
  PetscMPIInt signal = NO_MESSAGE;
  PetscMPIInt message_source = (idx_non_current_block * nprocs_per_jacobi_block) + proc_local_rank;
  PetscMPIInt message_dest = (idx_non_current_block * nprocs_per_jacobi_block) + proc_local_rank;

  for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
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
  PetscCall(create_vector(comm_jacobi_block, &alpha, s, VECMPI));
  PetscCall(create_vector(comm_jacobi_block, &x, n_mesh_points, VECMPI));

  PetscCall(VecSet(alpha, 0.0));

  PetscCall(VecDuplicate(x, &b));
  PetscCall(VecDuplicate(x, &u));
  PetscCall(VecSet(u, ONE));

  PetscCall(divideSubDomainIntoBlockMatrices(comm_jacobi_block, A_block_jacobi, A_block_jacobi_subMat, is_cols_block_jacobi, rank_jacobi_block, njacobi_blocks, proc_local_rank, nprocs_per_jacobi_block));

  PetscCall(ISCreateStride(comm_jacobi_block, jacobi_block_size, ZERO, ONE, &is_jacobi_vec_parts));

  for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
  {
    PetscCall(ISCreateStride(comm_jacobi_block, jacobi_block_size, (i * (jacobi_block_size)), ONE, &is_merged_vec[i]));
    PetscCall(VecScatterCreate(b_block_jacobi[i], is_jacobi_vec_parts, b, is_merged_vec[i], &scatter_jacobi_vec_part_to_merged_vec[i]));
  }

  // PetscCall(computeTheRightHandSideWithInitialGuess(comm_jacobi_block, scatter_jacobi_vec_part_to_merged_vec, A_block_jacobi, &b, b_block_jacobi, u, rank_jacobi_block, jacobi_block_size, nprocs_per_jacobi_block, proc_local_rank));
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
  if (rank_jacobi_block == 0)
  {
    ksp_prefix = "outer1_";
    pc_prefix = "outer1_";
  }

  if (rank_jacobi_block == 1)
  {
    ksp_prefix = "outer2_";
    pc_prefix = "outer2_";
  }

  PetscCall(initializeKSP(comm_jacobi_block, &outer_ksp, R, rank_jacobi_block, PETSC_TRUE, ksp_prefix, pc_prefix));
  PetscCall(offloadJunk_00001(comm_jacobi_block, rank_jacobi_block, 2));

  PetscCall(VecGetLocalSize(x_block_jacobi[rank_jacobi_block], &vec_local_size));
  PetscCall(VecDuplicate(b_block_jacobi[rank_jacobi_block], &local_right_side_vector));

  PetscCall(VecGetLocalSize(x, &x_local_size));
  PetscCall(VecGetLocalSize(x_block_jacobi[rank_jacobi_block], &x_part_local_size));

  PetscCall(PetscMalloc1(x_part_local_size, &vec_local_idx));
  for (PetscMPIInt i = 0; i < (x_part_local_size); i++)
  {
    vec_local_idx[i] = (proc_local_rank * x_part_local_size) + i;
  }
  PetscCall(PetscMalloc1(x_part_local_size, &vector_to_insert_into_matrix_column));

  Vec local_residual = NULL;
  PetscCall(VecDuplicate(x_block_jacobi[idx_non_current_block], &local_residual));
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

  PetscCall(PetscLogStagePop()); // XXX: profiling

  PetscCall(PetscBarrier(NULL));
  double start_time, end_time;
  start_time = MPI_Wtime();

  do
  {

    // XXX: profiling
    // PetscCall(PetscLogStagePush(inner_solver_stage));
    // XXX: profiling
    for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
    {
      PetscCall(VecCopy(x_block_jacobi[i], x_part_minimized_prev_iteration[i]));
    }

    splitting_iterations_count = 0;
    while (splitting_iterations_count < m_splittings_iterations)
    {

      n_vectors_inserted = (n_vectors_inserted % s);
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

    PetscCall(MatAssemblyBegin(S, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(S, MAT_FINAL_ASSEMBLY));

    // PetscCall(PetscLogStagePop()); // XXX: profiling

    PetscCall(MatAssemblyBegin(R, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(R, MAT_FINAL_ASSEMBLY));

    // XXX: profiling
    // PetscCall(PetscLogStagePush(outer_solver_stage));
    // XXX: profiling

    PetscCall(outer_solver_lsqr(comm_jacobi_block, outer_ksp, vec_buffer, R, S, alpha, b_block_jacobi[rank_jacobi_block], rank_jacobi_block, number_of_iterations));
    // PetscCall(outer_solver(comm_jacobi_block, outer_ksp, vec_buffer, R, S, R_transpose_R, vec_R_transpose_times_b, alpha, b_block_jacobi[rank_jacobi_block], rank_jacobi_block, s, number_of_iterations));
    // PetscCall(outer_solver_cgne(comm_jacobi_block, outer_ksp, vec_buffer, R, S, alpha, b_block_jacobi[rank_jacobi_block], rank_jacobi_block, number_of_iterations));
    PetscCall(VecCopy(vec_buffer, x_block_jacobi[rank_jacobi_block])); // Mise à jour du vecteur solution local
    PetscCall(comm_sync_send_and_receive(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));

    scalar_buffer = 0;
    approximation_residual_infinity_norm = ZERO;
    for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
    {
      PetscCall(VecWAXPY(vec_buffer, -1.0, x_part_minimized_prev_iteration[i], x_block_jacobi[i]));
      PetscCall(VecNorm(vec_buffer, NORM_INFINITY, &scalar_buffer));
      if (approximation_residual_infinity_norm < scalar_buffer)
      {
        approximation_residual_infinity_norm = scalar_buffer;
      }
    }

    PetscCall(printResidualNorm(comm_jacobi_block, rank_jacobi_block, approximation_residual_infinity_norm, number_of_iterations));

    if (approximation_residual_infinity_norm <= PetscMax(absolute_tolerance, relative_tolerance))
    {
      signal = TERMINATE_SIGNAL;
    }

    number_of_iterations = number_of_iterations + 1;

    // PetscCall(PetscLogStagePop()); // XXX: profiling

  } while (signal != TERMINATE_SIGNAL);

  PetscCall(PetscBarrier(NULL));

  PetscCallMPI(MPI_Barrier(MPI_COMM_WORLD));
  end_time = MPI_Wtime();
  PetscCall(PetscBarrier(NULL));

  // XXX: profiling
  PetscCall(PetscLogStagePush(last_stage));
  // XXX: profiling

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

  for (PetscInt i = 0; i < njacobi_blocks; i++)
  {
    PetscCall(ISDestroy(&is_cols_block_jacobi[i]));
    PetscCall(VecDestroy(&x_block_jacobi[i]));
    PetscCall(VecDestroy(&b_block_jacobi[i]));
    PetscCall(MatDestroy(&A_block_jacobi_subMat[i]));
    PetscCall(VecScatterDestroy(&scatter_jacobi_vec_part_to_merged_vec[i]));
    PetscCall(ISDestroy(&is_merged_vec[i]));
  }

  PetscFree(vec_local_idx);
  PetscFree(vector_to_insert_into_matrix_column);
  PetscCall(ISDestroy(&is_jacobi_vec_parts));
  PetscCall(VecDestroy(&local_right_side_vector));
  PetscCall(VecDestroy(&local_residual));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(VecDestroy(&u));
  PetscCall(MatDestroy(&A_block_jacobi));
  PetscCall(MatDestroy(&S));
  PetscCall(MatDestroy(&R));

  PetscCall(KSPDestroy(&inner_ksp));
  PetscCall(KSPDestroy(&outer_ksp));
  PetscCall(MatDestroy(&R_transpose_R));
  PetscCall(VecDestroy(&vec_R_transpose_times_b));
  PetscCall(VecDestroy(&alpha));

  PetscCall(PetscSubcommDestroy(&sub_comm_context));
  PetscCall(PetscCommDestroy(&dcomm));

  PetscCall(PetscLogStagePop()); // XXX: profiling
  PetscCall(PetscFinalize());
  return 0;
}

// #endif

// PetscCall(VecWAXPY(local_iterates_difference, -1.0, x_part_minimized_prev_iterate, x_block_jacobi[rank_jacobi_block]));
// PetscCall(VecNorm(local_iterates_difference, NORM_INFINITY, &local_iterates_difference_norm_inf));
// PetscCall(VecNorm(x_block_jacobi[rank_jacobi_block], NORM_INFINITY, &current_iterate_norm_inf));
// PetscCall(printResidualNorm(comm_jacobi_block, rank_jacobi_block, local_iterates_difference_norm_inf, number_of_iterations));
// if (local_iterates_difference_norm_inf <= PetscMax(absolute_tolerance, relative_tolerance * current_iterate_norm_inf))
//   send_signal = CONVERGENCE_SIGNAL;

// PetscCall(comm_sync_send_and_receive(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));
// PetscCall(VecScatterBegin(scatter_jacobi_vec_part_to_merged_vec[rank_jacobi_block], x_block_jacobi[rank_jacobi_block], x, INSERT_VALUES, SCATTER_FORWARD));
// PetscCall(VecScatterEnd(scatter_jacobi_vec_part_to_merged_vec[rank_jacobi_block], x_block_jacobi[rank_jacobi_block], x, INSERT_VALUES, SCATTER_FORWARD));
// PetscCall(VecScatterBegin(scatter_jacobi_vec_part_to_merged_vec[idx_non_current_block], x_block_jacobi[idx_non_current_block], x, INSERT_VALUES, SCATTER_FORWARD));
// PetscCall(VecScatterEnd(scatter_jacobi_vec_part_to_merged_vec[idx_non_current_block], x_block_jacobi[idx_non_current_block], x, INSERT_VALUES, SCATTER_FORWARD));

// PetscCall(computeFinalResidualNorm(A_block_jacobi, x, b_block_jacobi, rank_jacobi_block, proc_local_rank, &norm));
///

///
// PetscCall(printFinalResidualNorm(norm));

// int main(int argc, char **argv)
// {

//   Mat A_block_jacobi = NULL;
//   Vec x = NULL; // vector of unknows
//   Vec b = NULL; // right hand side vector
//   Vec x_initial_guess = NULL;
//   PetscInt s;
//   PetscInt nprocs;
//   PetscMPIInt proc_global_rank;
//   PetscInt n_mesh_lines = 4;
//   PetscInt n_mesh_columns = 4;
//   PetscMPIInt njacobi_blocks;
//   PetscMPIInt rank_jacobi_block;
//   PetscMPIInt proc_local_rank;
//   PetscInt n_mesh_points;
//   PetscInt jacobi_block_size;
//   PetscMPIInt nprocs_per_jacobi_block = 1;
//   PetscScalar relative_tolerance = 1e-5;
//   PetscSubcomm sub_comm_context;
//   MPI_Comm dcomm;
//   MPI_Comm comm_jacobi_block;
//   // PetscMPIInt send_signal = NO_SIGNAL;
//   // PetscMPIInt rcv_signal = NO_SIGNAL;

//   IS is_jacobi_vec_parts;
//   PetscInt number_of_iterations = ZERO;
//   PetscMPIInt idx_non_current_block;
//   PetscScalar approximation_residual_infinity_norm = PETSC_MAX_REAL;
//   KSP inner_ksp = NULL;
//   KSP outer_ksp = NULL;
//   PetscMPIInt vec_local_size = ZERO;

//   PetscInt *vec_local_idx = NULL;
//   PetscMPIInt x_local_size;
//   PetscMPIInt x_part_local_size;
//   PetscScalar *vector_to_insert_into_matrix_column;
//   Vec local_right_side_vector = NULL;
//   Vec mat_mult_vec_result = NULL;

//   // Minimization variables

//   Mat R = NULL;
//   Mat S = NULL;
//   PetscInt n_vectors_inserted = ZERO;
//   Vec approximate_residual = NULL;

//   PetscFunctionBeginUser;
//   PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
//   PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &proc_global_rank));
//   PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &nprocs));

//   PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &n_mesh_lines, NULL));
//   PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n_mesh_columns, NULL));
//   PetscCall(PetscOptionsGetInt(NULL, NULL, "-s", &s, NULL));
//   PetscCall(PetscOptionsGetInt(NULL, NULL, "-npb", &nprocs_per_jacobi_block, NULL));
//   PetscCall(PetscOptionsGetReal(NULL, NULL, "-rtol", &relative_tolerance, NULL));

//   PetscCall(computeDimensionRelatedVariables(nprocs, nprocs_per_jacobi_block, proc_global_rank, n_mesh_lines, n_mesh_columns, &njacobi_blocks, &rank_jacobi_block, &proc_local_rank, &n_mesh_points, &jacobi_block_size));
//   PetscAssert((n_mesh_points % nprocs == 0), PETSC_COMM_WORLD, PETSC_ERR_ARG_SIZ, "Number of grid points should be divisible by the number of procs \n Programm exit ...\n");
//   sub_comm_context = NULL;
//   PetscCall(PetscCommDuplicate(PETSC_COMM_WORLD, &dcomm, NULL));
//   PetscCall(PetscSubcommCreate(dcomm, &sub_comm_context));
//   PetscCall(PetscSubcommSetNumber(sub_comm_context, njacobi_blocks));
//   PetscCall(PetscSubcommSetType(sub_comm_context, PETSC_SUBCOMM_CONTIGUOUS));
//   comm_jacobi_block = PetscSubcommChild(sub_comm_context);

//   idx_non_current_block = (rank_jacobi_block == ZERO) ? ONE : ZERO;
//   IS is_cols_block_jacobi[njacobi_blocks];
//   Mat A_block_jacobi_subMat[njacobi_blocks];
//   Vec b_block_jacobi[njacobi_blocks];
//   Vec x_block_jacobi[njacobi_blocks];
//   Vec x_part_minimized_prev_iteration[njacobi_blocks];
//   VecScatter scatter_jacobi_vec_part_to_merged_vec[njacobi_blocks];
//   IS is_merged_vec[njacobi_blocks];
//   Mat R_transpose_R = NULL;
//   Vec vec_R_transpose_times_b = NULL;
//   Vec alpha = NULL;
//   PetscMPIInt signal = NO_MESSAGE;
//   PetscMPIInt message_source = (idx_non_current_block * nprocs_per_jacobi_block) + proc_local_rank;
//   PetscMPIInt message_dest = (idx_non_current_block * nprocs_per_jacobi_block) + proc_local_rank;

//   for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
//   {
//     PetscCall(create_vector(comm_jacobi_block, &b_block_jacobi[i], jacobi_block_size, VECMPI));
//     PetscCall(create_vector(comm_jacobi_block, &x_block_jacobi[i], jacobi_block_size, VECMPI));
//     PetscCall(create_vector(comm_jacobi_block, &x_part_minimized_prev_iteration[i], jacobi_block_size, VECMPI));
//   }

//   PetscCall(create_matrix_sparse(comm_jacobi_block, &A_block_jacobi, n_mesh_points / njacobi_blocks, n_mesh_points, MATMPIAIJ, 5, 5));
//   PetscCall(poisson2DMatrix(&A_block_jacobi, n_mesh_lines, n_mesh_columns, rank_jacobi_block, njacobi_blocks));

//   /* Nouvelles variables*/
//   PetscInt m_splittings_iterations = 4;
//   PetscInt splitting_iterations_count = 0;
//   Vec vec_buffer;
//   PetscScalar scalar_buffer = 0;
//   PetscCall(VecDuplicate(x_block_jacobi[rank_jacobi_block], &vec_buffer));
//   /**/

//   PetscCall(create_matrix_dense(comm_jacobi_block, &R, n_mesh_points / njacobi_blocks, s, MATMPIDENSE));
//   PetscCall(MatZeroEntries(R));
//   PetscCall(MatAssemblyBegin(R, MAT_FINAL_ASSEMBLY));
//   PetscCall(MatAssemblyEnd(R, MAT_FINAL_ASSEMBLY));

//   PetscCall(create_matrix_dense(comm_jacobi_block, &S, n_mesh_points / njacobi_blocks, s, MATMPIDENSE));
//   PetscCall(MatZeroEntries(S));
//   PetscCall(MatAssemblyBegin(S, MAT_FINAL_ASSEMBLY));
//   PetscCall(MatAssemblyEnd(S, MAT_FINAL_ASSEMBLY));

//   PetscCall(create_matrix_dense(comm_jacobi_block, &R_transpose_R, s, s, MATMPIDENSE));
//   PetscCall(MatZeroEntries(R_transpose_R));
//   PetscCall(MatAssemblyBegin(R_transpose_R, MAT_FINAL_ASSEMBLY));
//   PetscCall(MatAssemblyEnd(R_transpose_R, MAT_FINAL_ASSEMBLY));

//   PetscCall(create_vector(comm_jacobi_block, &vec_R_transpose_times_b, s, VECMPI));
//   PetscCall(create_vector(comm_jacobi_block, &alpha, s, VECMPI));
//   PetscCall(create_vector(comm_jacobi_block, &x, n_mesh_points, VECMPI));

//   PetscCall(VecDuplicate(x, &b));
//   PetscCall(VecDuplicate(x, &x_initial_guess));
//   PetscCall(VecSet(x_initial_guess, ONE));

//   PetscCall(divideSubDomainIntoBlockMatrices(comm_jacobi_block, A_block_jacobi, A_block_jacobi_subMat, is_cols_block_jacobi, rank_jacobi_block, njacobi_blocks, proc_local_rank, nprocs_per_jacobi_block));

//   PetscCall(ISCreateStride(comm_jacobi_block, jacobi_block_size, ZERO, ONE, &is_jacobi_vec_parts));

//   for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
//   {
//     PetscCall(ISCreateStride(comm_jacobi_block, jacobi_block_size, (i * (jacobi_block_size)), ONE, &is_merged_vec[i]));
//     PetscCall(VecScatterCreate(b_block_jacobi[i], is_jacobi_vec_parts, b, is_merged_vec[i], &scatter_jacobi_vec_part_to_merged_vec[i]));
//   }

//   // PetscCall(computeTheRightHandSideWithInitialGuess(comm_jacobi_block, scatter_jacobi_vec_part_to_merged_vec, A_block_jacobi, &b, b_block_jacobi, x_initial_guess, rank_jacobi_block, jacobi_block_size, nprocs_per_jacobi_block, proc_local_rank));
//   PetscCall(computeTheRightHandSideWithInitialGuess(comm_jacobi_block, scatter_jacobi_vec_part_to_merged_vec, A_block_jacobi, b, b_block_jacobi, u, rank_jacobi_block, message_source, message_dest));

//   PetscCall(initializeKSP(comm_jacobi_block, &inner_ksp, A_block_jacobi_subMat[rank_jacobi_block], rank_jacobi_block, PETSC_FALSE, INNER_KSP_PREFIX, INNER_PC_PREFIX));
//   PetscCall(initializeKSP(comm_jacobi_block, &outer_ksp, NULL, rank_jacobi_block, PETSC_TRUE, OUTER_KSP_PREFIX, OUTER_PC_PREFIX));

//   PetscCall(VecGetLocalSize(x_block_jacobi[rank_jacobi_block], &vec_local_size));

//   // PetscCall(VecDuplicate(x_block_jacobi[rank_jacobi_block], &x_part_minimized_prev_iteration));
//   PetscCall(VecDuplicate(x_block_jacobi[rank_jacobi_block], &approximate_residual));

//   PetscCall(VecDuplicate(b_block_jacobi[rank_jacobi_block], &local_right_side_vector));
//   PetscCall(VecDuplicate(b_block_jacobi[rank_jacobi_block], &mat_mult_vec_result));

//   PetscCall(VecGetLocalSize(x, &x_local_size));
//   PetscCall(VecGetLocalSize(x_block_jacobi[rank_jacobi_block], &x_part_local_size));

//   PetscCall(PetscMalloc1(x_part_local_size, &vec_local_idx));
//   for (PetscMPIInt i = 0; i < (x_part_local_size); i++)
//   {
//     vec_local_idx[i] = (proc_local_rank * x_part_local_size) + i;
//   }
//   PetscCall(PetscMalloc1(x_part_local_size, &vector_to_insert_into_matrix_column));

//   PetscCallMPI(MPI_Barrier(MPI_COMM_WORLD));
//   double start_time, end_time;
//   start_time = MPI_Wtime();

//   do
//   {
//     for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
//     {
//       PetscCall(VecCopy(x_block_jacobi[i], x_part_minimized_prev_iteration[i]));
//     }

//     splitting_iterations_count = 0;
//     while (splitting_iterations_count < m_splittings_iterations)
//     {
//       n_vectors_inserted = (n_vectors_inserted % s);
//       PetscCall(updateLocalRHS(local_right_side_vector, A_block_jacobi_subMat, x_block_jacobi, b_block_jacobi, mat_mult_vec_result, rank_jacobi_block));
//       PetscCall(inner_solver(comm_jacobi_block, inner_ksp, A_block_jacobi_subMat, x_block_jacobi, b_block_jacobi, local_right_side_vector, rank_jacobi_block, NULL, number_of_iterations));

//       /*deplacer ceci avant l'echange de données*/
//       PetscCall(VecGetValues(x_block_jacobi[rank_jacobi_block], x_part_local_size, vec_local_idx, vector_to_insert_into_matrix_column));
//       PetscCall(MatSetValuesLocal(S, x_part_local_size, vec_local_idx, ONE, &n_vectors_inserted, vector_to_insert_into_matrix_column, INSERT_VALUES));

//       PetscCall(comm_sync_send_and_receive(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));

//       /*remplir ici les colonnes de R de sorte que la taille de R soit n x s (attention, nous avons une nouvelle definition du s)*/
//       PetscCall(VecZeroEntries(vec_buffer));
//       PetscCall(MatMult(A_block_jacobi_subMat[rank_jacobi_block], x_block_jacobi[rank_jacobi_block], vec_buffer));
//       PetscCall(MatMultAdd(A_block_jacobi_subMat[idx_non_current_block], x_block_jacobi[idx_non_current_block], vec_buffer, vec_buffer));
//       PetscCall(VecGetValues(vec_buffer, x_part_local_size, vec_local_idx, vector_to_insert_into_matrix_column));
//       PetscCall(MatSetValuesLocal(R, x_part_local_size, vec_local_idx, ONE, &n_vectors_inserted, vector_to_insert_into_matrix_column, INSERT_VALUES));

//       n_vectors_inserted++;
//       splitting_iterations_count++;
//     }

//     /*Si S n'est pas utilise immediatement, on peut separe le debut de l'assemblage et la fin de l'assemblage*/
//     PetscCall(MatAssemblyBegin(S, MAT_FINAL_ASSEMBLY));
//     PetscCall(MatAssemblyEnd(S, MAT_FINAL_ASSEMBLY));

//     PetscCall(MatAssemblyBegin(R, MAT_FINAL_ASSEMBLY));
//     PetscCall(MatAssemblyEnd(R, MAT_FINAL_ASSEMBLY));

//     /* Difference #1 avec la version semi-local ici */
//     // PetscCall(MatMatMult(A_block_jacobi_subMat[rank_jacobi_block], S, MAT_REUSE_MATRIX, PETSC_DETERMINE, &R));
//     /**********/
//     /**********/
//     /**********/
//     /**********/
//     /**********/

//     PetscCall(outer_solver(comm_jacobi_block, outer_ksp, vec_buffer, R, S, R_transpose_R, vec_R_transpose_times_b, alpha, b_block_jacobi[rank_jacobi_block], rank_jacobi_block, s, number_of_iterations));
//     PetscCall(VecCopy(vec_buffer, x_block_jacobi[rank_jacobi_block])); // Mise à jour du vecteur solution local
//     PetscCall(comm_sync_send_and_receive(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));

//     scalar_buffer = 0;
//     approximation_residual_infinity_norm = 0;
//     for (PetscMPIInt i = 0; i < njacobi_blocks; i++)
//     {
//       PetscCall(VecWAXPY(vec_buffer, -1.0, x_part_minimized_prev_iteration[i], x_block_jacobi[i]));
//       PetscCall(VecNorm(vec_buffer, NORM_INFINITY, &scalar_buffer));
//       if (approximation_residual_infinity_norm < scalar_buffer)
//       {
//         approximation_residual_infinity_norm = scalar_buffer;
//       }
//     }

//     PetscCall(printResidualNorm(comm_jacobi_block, rank_jacobi_block, approximation_residual_infinity_norm, number_of_iterations));

//     if (PetscApproximateLTE(approximation_residual_infinity_norm, relative_tolerance))
//     {
//       signal = TERMINATE_SIGNAL;
//     }

//     number_of_iterations = number_of_iterations + 1;

//   } while (signal != TERMINATE_SIGNAL);

//   PetscCallMPI(MPI_Barrier(MPI_COMM_WORLD));
//   end_time = MPI_Wtime();
//   PetscCall(printElapsedTime(start_time, end_time));
//   PetscCall(printTotalNumberOfIterations_2(comm_jacobi_block, rank_jacobi_block, number_of_iterations, m_splittings_iterations));

//   PetscCall(comm_sync_send_and_receive_final(x_block_jacobi, vec_local_size, message_dest, message_source, rank_jacobi_block, idx_non_current_block));

//   PetscCall(VecScatterBegin(scatter_jacobi_vec_part_to_merged_vec[rank_jacobi_block], x_block_jacobi[rank_jacobi_block], x, INSERT_VALUES, SCATTER_FORWARD));
//   PetscCall(VecScatterEnd(scatter_jacobi_vec_part_to_merged_vec[rank_jacobi_block], x_block_jacobi[rank_jacobi_block], x, INSERT_VALUES, SCATTER_FORWARD));
//   PetscCall(VecScatterBegin(scatter_jacobi_vec_part_to_merged_vec[idx_non_current_block], x_block_jacobi[idx_non_current_block], x, INSERT_VALUES, SCATTER_FORWARD));
//   PetscCall(VecScatterEnd(scatter_jacobi_vec_part_to_merged_vec[idx_non_current_block], x_block_jacobi[idx_non_current_block], x, INSERT_VALUES, SCATTER_FORWARD));

//   PetscScalar direct_residual_norm;
//   PetscCall(computeFinalResidualNorm(A_block_jacobi, &x, b_block_jacobi, rank_jacobi_block, proc_global_rank, &direct_residual_norm));

//   PetscCall(printFinalResidualNorm(direct_residual_norm));

//   for (PetscInt i = 0; i < njacobi_blocks; i++)
//   {
//     PetscCall(ISDestroy(&is_cols_block_jacobi[i]));
//     PetscCall(VecDestroy(&x_block_jacobi[i]));
//     PetscCall(VecDestroy(&b_block_jacobi[i]));
//     PetscCall(MatDestroy(&A_block_jacobi_subMat[i]));
//     PetscCall(VecScatterDestroy(&scatter_jacobi_vec_part_to_merged_vec[i]));
//     PetscCall(ISDestroy(&is_merged_vec[i]));
//     PetscCall(VecDestroy(&x_part_minimized_prev_iteration[i]));
//   }

//   PetscFree(vec_local_idx);
//   PetscFree(vector_to_insert_into_matrix_column);
//   PetscCall(VecDestroy(&approximate_residual));
//   PetscCall(ISDestroy(&is_jacobi_vec_parts));
//   PetscCall(VecDestroy(&local_right_side_vector));
//   PetscCall(VecDestroy(&mat_mult_vec_result));
//   PetscCall(VecDestroy(&x));
//   PetscCall(VecDestroy(&b));
//   PetscCall(VecDestroy(&x_initial_guess));
//   PetscCall(MatDestroy(&A_block_jacobi));
//   PetscCall(MatDestroy(&S));
//   PetscCall(MatDestroy(&R));

//   PetscCall(KSPDestroy(&inner_ksp));
//   PetscCall(KSPDestroy(&outer_ksp));
//   PetscCall(MatDestroy(&R_transpose_R));
//   PetscCall(VecDestroy(&vec_R_transpose_times_b));
//   PetscCall(VecDestroy(&alpha));

//   PetscCall(PetscSubcommDestroy(&sub_comm_context));
//   PetscCall(PetscCommDestroy(&dcomm));
//   PetscCall(PetscFinalize());
//   return 0;
// }

// PetscCall(comm_sync_convergence_detection(&signal, send_signal, rcv_signal, message_dest, message_source, rank_jacobi_block, idx_non_current_block, proc_local_rank));
// PetscCallMPI(MPI_Bcast(&signal, ONE, MPIU_INT, proc_local_rank, comm_jacobi_block));

/*Ici c'est b qui devra etre utilisé dans la partie droite, et non une partie de b */
// PetscCall(updateLocalRHS(local_right_side_vector, A_block_jacobi_subMat, x_block_jacobi, b_block_jacobi, mat_mult_vec_result, rank_jacobi_block));

// #ifdef VERSION1
//     PetscCall(outer_solver(comm_jacobi_block, outer_ksp, x_block_jacobi[rank_jacobi_block], R, S, R_transpose_R, vec_R_transpose_times_b, alpha, b_block_jacobi[rank_jacobi_block], rank_jacobi_block, s, number_of_iterations));
// #endif
// #ifdef VERSION2
//     PetscCall(updateLocalRHS(local_right_side_vector, A_block_jacobi_subMat, x_block_jacobi, b_block_jacobi, mat_mult_vec_result, rank_jacobi_block));
//     PetscCall(outer_solver(comm_jacobi_block, outer_ksp, x_block_jacobi[rank_jacobi_block], R, S, R_transpose_R, vec_R_transpose_times_b, alpha, local_right_side_vector, rank_jacobi_block, s, number_of_iterations));
// #endif