import gmsh
import sys
import argparse

# Construct the argument parser
parser = argparse.ArgumentParser("Mesh constructor for the beam domain")

parser.add_argument(
    "--length-x", "-Lx", default=8.0, help="Length in the x Cartesian direction"
)
parser.add_argument(
    "--length-y", "-Ly", default=1.0, help="Length in the y Cartesian direction"
)
parser.add_argument(
    "--mesh-refinement",
    "-lc",
    default=0.1,
    type=float,
    help="Mesh refinement for gmsh.",
)
parser.add_argument("--popup", action="store_true", help="Wheter to show the popup")

# Get the args
args = parser.parse_args()

# Before using any functions in the Python API, Gmsh must be initialized:
gmsh.initialize()

# Add the beam model
gmsh.model.add("beam")

# Mesh refinement
lc = args.mesh_refinement

# Geometry definition
Lx = args.length_x
Ly = args.length_y

# Geometry points rectangle
gmsh.model.geo.addPoint(0.0, 0.0, 0, lc, 1)  # lower left corner
gmsh.model.geo.addPoint(Lx, 0.0, 0, lc, 2)  # lower right corner
gmsh.model.geo.addPoint(Lx, Ly, 0, lc, 3)  # upper right corner
gmsh.model.geo.addPoint(0.0, Ly, 0, lc, 4)  # upper left corner

# Define lines for the rectangle
gmsh.model.geo.addLine(1, 2, 1)  # bottom edge
gmsh.model.geo.addLine(2, 3, 2)  # right edge
gmsh.model.geo.addLine(3, 4, 3)  # top edge
gmsh.model.geo.addLine(4, 1, 4)  # left edge

# Define curve loop for the rectangle
gmsh.model.geo.addCurveLoop([1, 2, 3, 4], 1, reorient=True)

# Define surface
gmsh.model.geo.addPlaneSurface([1], 1)

gmsh.model.geo.synchronize()

gmsh.model.mesh.setRecombine(2, 1)

gmsh.model.mesh.generate(2)

gmsh.write("beam.inp")

if args.popup:
    gmsh.fltk.run()

gmsh.finalize()
