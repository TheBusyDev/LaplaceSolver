#!/bin/bash

n_points=(16 32 64 128 256)
n_cores=(1 2 4)
max_n_threads=2
max_iter=1e5
tol=0.0 # disable check on tolerance

# cd to script directory and clean up old results
cd "$(dirname "$0")"
rm *.csv *.vtk *.png

# copy GetPot file
cp sinusoidal.pot tmp.pot
sed -i -e "/max_iter = /c\max_iter = $max_iter" tmp.pot
sed -i -e "/tol = /c\tol = $tol" tmp.pot

# perform scalability test
for np in ${n_points[@]}
do
  n_tests=$(( 2500 / np ))
  n_tests=$(( n_tests > 1 ? n_tests : 1 )) # keep at least 1 test!

  sed -i -e "/n = /c\n = $np" tmp.pot
  sed -i -e "/n_tests = /c\n_tests = $n_tests" tmp.pot

  for nc in ${n_cores[@]}
  do
    # create results directory
    results_dir="data/${np}points/${nc}cores"
    mkdir -p $results_dir

    printf "\n\n\n--------- "
    printf "New test with $np points and $nc cores"
    printf " ----------\n\n"
    OMP_NUM_THREADS=1 mpirun -n $nc ../main -f tmp.pot

    if [ $nc != 1 ]
    then
      OMP_NUM_THREADS=$max_n_threads mpirun -n $nc ../main -f tmp.pot
    fi

    # move results to results directory
    mv solution.{csv,vtk} $results_dir/.
  done
done

mv performance.csv data/.
printf "\n\n\nDone! Results are saved in $(realpath data)...\n"

# remove temporary GetPot file and exit
rm tmp.pot
exit 0