CXX       = mpic++
CXXFLAGS ?= -std=c++20
CPPFLAGS ?= -fopenmp -Wall -pedantic -I./include

EXEC     = main
LDFLAGS  = -fopenmp
LDLIBS   =

SRC      = $(wildcard src/*.cpp)
HEADERS  = $(wildcard include/*.hpp)
OBJ      = $(SRC:.cpp=.o)

# Target-specific variables
all:   CPPFLAGS += -march=native -O3 -DNDEBUG
debug: CPPFLAGS += -O0 -g --coverage
debug: LDLIBS   += -lgcov

all:   $(EXEC)
debug: $(EXEC)

$(EXEC): $(OBJ)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

%.o: %.cpp $(HEADERS)
	$(CXX) -c $(CPPFLAGS) $(CXXFLAGS) $< -o $@

clean:
	$(RM) src/*.o

distclean: clean
	$(RM) $(EXEC)
	$(RM) **/*.gcda **/*.gcno
	$(RM) *~

run: all
	@echo ""
	./$(EXEC)

doc:
	@mkdir -p doc
	doxygen Doxyfile

