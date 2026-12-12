#include "protocol.hpp"
#include <algorithm>

#include <geogram/basic/common.h>
#include <geogram/basic/command_line_args.h>
#include <geogram/mesh/mesh.h>
#include <geogram/mesh/mesh_repair.h>

MeshData repair(const MeshData& input, const std::string& action) {
    if (action != "geogram_repair") {
        throw std::runtime_error("Unknown Geogram operation");
    }
    GEO::initialize();
    GEO::CmdLine::import_arg_group("algo");
    GEO::Mesh mesh;
    mesh.vertices.create_vertices(static_cast<GEO::index_t>(input.points.size()));
    for (GEO::index_t i = 0; i < mesh.vertices.nb(); ++i) {
        std::copy(input.points[i].begin(), input.points[i].end(), mesh.vertices.point_ptr(i));
    }
    for (const auto& face : input.faces) {
        mesh.facets.create_triangle(static_cast<GEO::index_t>(face[0]),
                                    static_cast<GEO::index_t>(face[1]),
                                    static_cast<GEO::index_t>(face[2]));
    }
    GEO::mesh_repair(mesh, GEO::MeshRepairMode(GEO::MESH_REPAIR_DEFAULT | GEO::MESH_REPAIR_QUIET), 1e-7);
    MeshData output;
    for (GEO::index_t i = 0; i < mesh.vertices.nb(); ++i) {
        const auto* point = mesh.vertices.point_ptr(i);
        output.points.push_back({point[0], point[1], point[2]});
    }
    for (GEO::index_t i = 0; i < mesh.facets.nb(); ++i) {
        if (mesh.facets.nb_vertices(i) != 3) {
            throw std::runtime_error("Geogram output was not triangular");
        }
        output.faces.push_back({mesh.facets.vertex(i, 0), mesh.facets.vertex(i, 1),
                                mesh.facets.vertex(i, 2)});
    }
    return output;
}

int main(int argc, char** argv) { return worker_main(argc, argv, repair); }
