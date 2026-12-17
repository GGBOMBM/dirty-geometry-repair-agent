FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ cmake git make libcgal-dev libeigen3-dev libocct-modeling-algorithms-dev libocct-modeling-data-dev \
    && rm -rf /var/lib/apt/lists/*

ARG GEOGRAM_TAG=v1.9.9
RUN git clone --depth 1 --branch "$GEOGRAM_TAG" --recursive https://github.com/BrunoLevy/geogram.git /tmp/geogram \
    && cmake -S /tmp/geogram -B /tmp/geogram-build -DCMAKE_BUILD_TYPE=Release \
        -DVORPALINE_PLATFORM=Linux64-gcc-dynamic -DGEOGRAM_LIB_ONLY=ON \
        -DGEOGRAM_WITH_GRAPHICS=OFF -DGEOGRAM_WITH_LUA=OFF -DGEOGRAM_WITH_HLBFGS=OFF \
        -DGEOGRAM_WITH_TRIANGLE=OFF -DGEOGRAM_WITH_TETGEN=OFF \
    && cmake --build /tmp/geogram-build --parallel 2 \
    && cmake --install /tmp/geogram-build && ldconfig \
    && rm -rf /tmp/geogram /tmp/geogram-build

RUN pip install --no-cache-dir 'numpy>=1.26' scipy 'meshio>=5.3,<6' 'shapely>=2,<3' 'libigl>=2.6.3,<3' \
    'manifold3d>=3,<4' 'trimesh>=4.12,<5' 'mapbox-earcut>=1,<3' networkx triangle

COPY mcp_servers/native/protocol.hpp mcp_servers/source_sandbox/runner.py /opt/mesh-source/
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HOME=/tmp
ENV MESH_SOURCE_CPP_FLAGS="-I/usr/include/eigen3 -I/usr/include/opencascade -I/usr/local/include/geogram1 -lgmp -lmpfr -lgeogram -lTKShHealing -lTKMesh -lTKBool -lTKBO -lTKPrim -lTKTopAlgo -lTKGeomAlgo -lTKBRep -lTKG3d -lTKG2d -lTKGeomBase -lTKMath -lTKernel -lTKOffset"
LABEL org.mesh-repair.source-tools="1" \
      org.mesh-repair.source-tools.libraries="Python: NumPy, SciPy, libigl, Trimesh, Manifold, meshio, Shapely, earcut, triangle, NetworkX. C++: CGAL, Geogram, OCCT modeling, Eigen (C++17)."
