#include "protocol.hpp"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/border.h>
#include <CGAL/Polygon_mesh_processing/orient_polygon_soup.h>
#include <CGAL/Polygon_mesh_processing/polygon_soup_to_polygon_mesh.h>
#include <CGAL/Polygon_mesh_processing/repair_polygon_soup.h>
#include <CGAL/Polygon_mesh_processing/stitch_borders.h>
#include <CGAL/Polygon_mesh_processing/triangulate_hole.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/boost/graph/iterator.h>
#include <map>

namespace PMP = CGAL::Polygon_mesh_processing;
using Point = CGAL::Exact_predicates_inexact_constructions_kernel::Point_3;
using Surface = CGAL::Surface_mesh<Point>;

// PMP::triangulate_hole itself handles large boundary loops; this is only a sanity
// cap. It used to be 64, which silently skipped every real hole in print models.
constexpr std::size_t kMaxHoleEdges = 4096;

MeshData repair(const MeshData& input, const std::string& action) {
    std::vector<Point> points;
    std::vector<std::vector<std::size_t>> faces;
    for (const auto& p : input.points) {
        points.emplace_back(p[0], p[1], p[2]);
    }
    for (const auto& face : input.faces) {
        faces.emplace_back(face.begin(), face.end());
    }
    if (action == "cgal_repair_soup") {
        PMP::repair_polygon_soup(points, faces);
        PMP::orient_polygon_soup(points, faces);
    }
    if (!PMP::is_polygon_soup_a_polygon_mesh(faces)) {
        throw std::runtime_error("CGAL requires a consistently oriented polygon mesh");
    }
    Surface mesh;
    PMP::polygon_soup_to_polygon_mesh(points, faces, mesh);
    if (action == "cgal_repair_soup") {
        PMP::stitch_borders(mesh);
    } else if (action == "cgal_fill_holes") {
        std::vector<Surface::Halfedge_index> cycles;
        PMP::extract_boundary_cycles(mesh, std::back_inserter(cycles));
        for (const auto start : cycles) {
            if (!CGAL::is_border(start, mesh)) {
                continue;
            }
            std::size_t size = 0;
            for (const auto edge : CGAL::halfedges_around_face(start, mesh)) {
                static_cast<void>(edge);
                ++size;
            }
            if (size < 3 || size > kMaxHoleEdges) {
                continue;
            }
            std::vector<Surface::Face_index> patch;
            PMP::triangulate_hole(mesh, start, std::back_inserter(patch));
        }
    } else {
        throw std::runtime_error("Unknown CGAL operation");
    }
    MeshData output;
    std::map<Surface::Vertex_index, std::size_t> indices;
    for (const auto vertex : mesh.vertices()) {
        const auto& point = mesh.point(vertex);
        indices.emplace(vertex, output.points.size());
        output.points.push_back({point.x(), point.y(), point.z()});
    }
    for (const auto face : mesh.faces()) {
        MeshData::Face triangle;
        std::size_t i = 0;
        for (const auto vertex : CGAL::vertices_around_face(mesh.halfedge(face), mesh)) {
            triangle.at(i++) = indices.at(vertex);
        }
        if (i != 3) {
            throw std::runtime_error("CGAL output was not triangular");
        }
        output.faces.push_back(triangle);
    }
    return output;
}

int main(int argc, char** argv) { return worker_main(argc, argv, repair); }
