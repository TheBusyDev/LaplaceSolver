'''
LOAD AND SAVE DATA FROM SCALABILITY TEST.
'''
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# get script directory
script_dir = os.path.dirname(__file__)
script_dir = os.path.abspath(script_dir)
# get data directory
data_dir = os.path.join(script_dir, "data")

# open performance csv file
perf_filename = os.path.join(data_dir, "performance.csv")

if not os.path.isfile(perf_filename):
  print(f"ERROR: {perf_filename} not found!")
  sys.exit(1)

data = np.loadtxt(perf_filename, delimiter=",", skiprows=1)

n_cores   = data[:, 0]
n_threads = data[:, 1]
n_points  = data[:, 2]
times     = data[:, 3]
l2_errors = data[:, 4]

# get number of points and number of tests for each mesh refinement
n_points, n_grid_tests = np.unique(n_points, return_counts=True)
n_grid_tests = n_grid_tests[0]

# extract L2 error norm for sequential execution
l2_errors = l2_errors[n_cores == 1]

# plot and save grid convergence
xticks  = n_points
xlabels = [f"{npt:.0f}" for npt in n_points]

plt.figure()

plt.loglog(n_points, l2_errors, '--o', label="L2 error norm")
plt.loglog(n_points, n_points**-1.0, '-', label=r"$n^{-1}$")
plt.loglog(n_points, n_points**-1.5, '-', label=r"$n^{-\frac{3}{2}}$")
plt.loglog(n_points, n_points**-2.0, '-', label=r"$n^{-2}$")

plt.title("Grid convergence in L2 error norm (log-log scale)")
plt.xticks(xticks, xlabels)
plt.xlabel("Number of points for each side of the domain ($n$)")
plt.grid(which="both", ls="-")
plt.legend()

plt.savefig(os.path.join(data_dir, "grid_conv.png"))
plt.close()

# plot and save speed-up and efficiency
x         = np.linspace(0, 1, len(n_points))
width     = 0.03 # bar width
max_displ = width * (n_grid_tests-1) / 2 # maximum displacement
spacing   = np.linspace(-max_displ, +max_displ, n_grid_tests) # spacing between bars

speedup_fig    = plt.figure()
efficiency_fig = plt.figure()

max_speedup = 0.0 # maximum speed-up

for i in range(n_grid_tests):
  x_i = x + spacing[i]
  nc  = n_cores[i]
  nt  = n_threads[i]

  # compute and plot speed-up
  speedup     = times[::n_grid_tests] / times[i::n_grid_tests]
  max_speedup = max(max_speedup, speedup.max())
  plt.figure(speedup_fig)
  plt.bar(x_i, speedup, width=width, label=f"{nc:.0f} core(s) x {nt:.0f} thread(s)")

  # compute and plot efficiency
  efficiency = speedup / (nc*nt)
  plt.figure(efficiency_fig)
  plt.bar(x_i, efficiency, width=width, label=f"{nc:.0f} core(s) x {nt:.0f} thread(s)")

# define x ticks
xticks  = x
xlabels = [f"{npt:.0f}" for npt in n_points]

# set properties for speed-up figure and save
yticks  = np.arange(0.25, max_speedup+0.25, 0.25)
ylabels = [f"{yt:.2f}x" for yt in yticks]

plt.figure(speedup_fig)
plt.title(r"Parallel speed-up = $t_{seq} / t_{par}$")
plt.xticks(xticks, xlabels)
plt.xlabel("Number of points for each side of the domain ($n$)")
plt.yticks(yticks, ylabels)
plt.ylabel("Speed-up")
plt.grid(axis='y')
plt.legend()

plt.savefig(os.path.join(data_dir, "speedup.png"))
plt.close()

# set properties for efficiency figure and save
yticks  = np.arange(0.0, 1.1, 0.1)
ylabels = [f"{yt:.2f}" for yt in yticks]

plt.figure(efficiency_fig)
plt.title(r"Parallel efficiency = $t_{seq} / ( t_{par} \cdot n_{threads})$")
plt.xticks(xticks, xlabels)
plt.xlabel("Number of points for each side of the domain ($n$)")
plt.yticks(yticks, ylabels)
plt.ylabel("Efficiency")
plt.grid(axis='y')
plt.legend()

plt.savefig(os.path.join(data_dir, "efficiency.png"))
plt.close()

# load solution for 128 points and 4 cores x 2 threads
sol_filename = os.path.join(data_dir, "128points", "4cores", "solution.csv")

if not os.path.isfile(sol_filename):
  print(f"ERROR: {sol_filename} not found!")
else:
  data = np.loadtxt(sol_filename, delimiter=",", skiprows=1)
  point_x =  data[:, 0]
  point_y =  data[:, 1]
  solution = data[:, 2]

  # plot solution and save
  plt.figure()
  plt.tripcolor(point_x, point_y, solution, cmap='turbo', vmin=-1.0, vmax=+1.0)
  plt.colorbar()
  plt.title("Solution with $n=128$ and 4 cores x 2 threads")
  plt.xlabel("x")
  plt.ylabel("y")
  plt.axis("equal")

  plt.savefig(os.path.join(data_dir, "solution.png"))
  plt.close()

print(f"Done! Images are saved in {data_dir}...")

sys.exit(0)