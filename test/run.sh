#!/bin/bash

n_points=(16 32 64 128 256 512)
n_cores=(1 2 4)
max_n_threads=2
max_iter=1e6

# cd to script directory and clean up old results
cd "$(dirname "$0")"
rm *.csv *.vtk *.png

# copy GetPot file
cp sinusoidal.pot tmp.pot
sed -i -e "/max_iter = /c\max_iter = $max_iter" tmp.pot

# perform scalability test
for np in ${n_points[@]}
do
  sed -i -e "/n = /c\n = $np" tmp.pot

  for nc in ${n_cores[@]}
  do
    # create results directory
    results_dir="data/${np}points/${nc}cores"
    mkdir -p $results_dir

    printf "\n\n\nStarting test with $np points and $nc cores...\n"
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

# remove temporary GetPot file and exit
rm tmp.pot
exit 0