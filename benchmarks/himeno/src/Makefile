PROJ_DIR=..
.DEFAULT_GOAL := all
  
SRC_DIR=${PROJ_DIR}/src
BIN_DIR=${PROJ_DIR}/bin
OBJ_DIR=${PROJ_DIR}/obj

CC = gcc
BMT_PROG = ${BIN_DIR}/bmt
PAD_PROG = ${BIN_DIR}/bmt_pad
AOS_PROG = ${BIN_DIR}/bmt_aos
AOS_PAD_PROG = ${BIN_DIR}/bmt_aos_pad
BMT_OBJS = ${OBJ_DIR}/himenoBMTxpa.o 
PAD_OBJS = ${OBJ_DIR}/himenoBMTxpa_pad.o 
AOS_OBJS = ${OBJ_DIR}/himenoBMTxpa_aos.o
AOS_PAD_OBJS = ${OBJ_DIR}/himenoBMTxpa_aos_pad.o
CFLAGS = -fopenmp -O3 -g
LDFLAGS = ${CFLAGS}

RM = rm
MKDIR = mkdir -p

${OBJ_DIR} ${BIN_DIR}:
	${MKDIR} $@

${OBJ_DIR}/%.o: %.c | ${OBJ_DIR}
	${CC} ${CFLAGS} ${INC} -c -o $@ $<

${OBJ_DIR}/%.o: ${UTIL_DIR}/%.c | ${OBJ_DIR}
	${CC} ${CFLAGS} ${INC} -c -o $@ $<

all : ${BMT_PROG} ${PAD_PROG} ${AOS_PROG} ${AOS_PAD_PROG}

${BMT_PROG} : ${BMT_OBJS} | ${BIN_DIR}
	${CC} ${CFLAGS} -o $@ ${BMT_OBJS} 

${PAD_PROG} : ${PAD_OBJS} | ${BIN_DIR}
	${CC} ${CFLAGS} -o $@ ${PAD_OBJS} 

${AOS_PROG} : ${AOS_OBJS} | ${BIN_DIR}
	${CC} ${CFLAGS} -o $@ ${AOS_OBJS} 

${AOS_PAD_PROG} : ${AOS_PAD_OBJS} | ${BIN_DIR}
	${CC} ${CFLAGS} -o $@ ${AOS_PAD_OBJS} 

clean :
	${RM} -f ${BMT_PROG} ${BMT_OBJS} ${PAD_PROG} ${PAD_OBJS} ${AOS_PROG} ${AOS_OBJS} ${AOS_PAD_PROG} ${AOS_PAD_OBJS}
