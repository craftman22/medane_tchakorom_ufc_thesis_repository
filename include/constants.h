#ifndef CONSTANTS_H
#define CONSTANTS_H


#define ZERO 0
#define ONE 1
#define MINUS_ONE -1


#define INNER_KSP_PREFIX "inner_"
#define INNER_PC_PREFIX "inner_"

#define OUTER_KSP_PREFIX "outer_"
#define OUTER_PC_PREFIX "outer_"

// Generate one block of jacobi blocks

#define NO_MESSAGE -14
#define NO_SIGNAL -15
#define CONVERGENCE_SIGNAL 418
#define DIVERGENCE_SIGNAL 421
#define TERMINATE_SIGNAL 884

#define TAG_INIT 0      
#define TAG_MULTISPLITTING_DATA 10      
#define TAG_MINIMIZATION_DATA 111
#define TAG_STATUS 30    
#define TAG_FINAL_DATA_EXCHANGE 40     
#define TAG_SEND_CV 123  
#define TAG_CANCEL_CV 1024    
#define TAG_SEND_RCV_GLOBAL_CV 888  
#define TAG_SEND_RCV_RIGHT_HAND_SIDE 333
// #define TAG_CONTROL 2   // Control or command messages
// #define TAG_TERMINATE 3 // Termination signal
// #define TAG_DATA_OUT_LOOP 6
#define TAG_SEND_RCV_VERDICT 111
#define TAG_SEND_RCV_VERIFICATION 114
#define TAG_SEND_RCV_PARTIAL_CV 117
#define TAG_SEND_RCV_RESPONSE 120



#define VERDICT_POSITIVE   1
#define VERDICT_NEGATIVE   -1


#define RESPONSE_POSITIVE   1
#define RESPONSE_NEUTRAL   0
#define RESPONSE_NEGATIVE   -1




#define BLOCK_RANK_ZERO 0
#define BLOCK_RANK_ONE 1





#define ROOT_NODE 0

#define LOCAL_ROOT_NODE 0

// #define CONVERGENCE_COUNT_MIN 4


typedef enum {
    NORMAL,
    WAIT4VERIFICATION,
    VERIFICATION,
    FINISHED
} State;


#endif // CONSTANTS_H