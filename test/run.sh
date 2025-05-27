#!/bin/bash

n_points=(16 32 64 128 256)
n_cores=(1 2 4)

# clean up old results
rm **/*.{csv,vtk}

# copy default GetPot file
cp default.pot tmp.pot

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
    mpirun -n $nc ../main -f tmp.pot

    # move results to results directory
    mv solution.{csv,vtk} $results_dir/.
  done
done

mv performance.csv data/.

# remove temporary GetPot file and exit
rm tmp.pot
exit 0