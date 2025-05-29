# --------------------------------
# IT MUST MATCH YOUR INSTALLATION!!
PACS_ROOT ?= /home/pacs/pacs-examples/Examples
# --------------------------------

PACS_INC = $(PACS_ROOT)/include
PACS_LIB = $(PACS_ROOT)/lib

CXX       = mpic++
CXXFLAGS ?= -std=c++20
CPPFLAGS ?= -fopenmp -Wall -I./include -I$(PACS_INC) -I$(mkVtkInc)

EXEC     = main
LDFLAGS  = -fopenmp -Wl,-rpath,$(PACS_LIB)
LDLIBS   = -L$(PACS_LIB) -lmuparser -L$(mkVtkLib) -lvtkCommonCore-9.0 -lvtkCommonDataModel-9.0 -lvtkIOCore-9.0 -lvtkIOLegacy-9.0

SRC      = $(wildcard src/*.cpp)
HEADERS  = $(wildcard include/*.hpp)
OBJ      = $(SRC:.cpp=.o)

# Target-specific variables
optimized: CPPFLAGS += -march=native -O3 -DNDEBUG
debug:     CPPFLAGS += -O0 -g --coverage
debug:     LDLIBS   += -lgcov

all:       optimized
optimized: $(EXEC)
debug:     $(EXEC)

muparser:
  cd $(PACS_ROOT)/../Extras/muparser
  ./install_PACS.sh
  cd -

$(EXEC): $(OBJ)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

%.o: %.cpp $(HEADERS)
	$(CXX) -c $(CPPFLAGS) $(CXXFLAGS) $< -o $@

clean:
	$(RM) src/*.o

distclean: clean
	$(RM) $(EXEC)
	$(RM) **/*.gcda **/*.gcno
	$(RM) *.csv *.vtk
	$(RM) *~

run: run_seq

run_seq: optimized
	@echo ""
	./$(EXEC)

run_par: optimized
	@echo ""
	OMP_NUM_THREADS=2 mpirun -n 2 ./$(EXEC)

test: optimized
	@echo ""
	@chmod u+x ./test/run.sh
	./test/run.sh

plot: optimized
	@echo ""
	python3 ./test/plot.py

doc:
	@mkdir -p doc
	doxygen Doxyfile

