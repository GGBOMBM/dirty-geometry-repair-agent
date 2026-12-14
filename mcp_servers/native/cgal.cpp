#include "protocol.hpp"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/border.h>
#include <CGAL/Polygon_mesh_processing/manifoldness.h>
#include <CGAL/Polygon_mesh_processing/orient_polygon_soup.h>
#include <CGAL/Polygon_mesh_processing/orient_polygon_soup_extension.h>
#include <CGAL/Polygon_mesh_processing/polygon_soup_to_polygon_mesh.h>
#include <CGAL/Polygon_mesh_processing/repair_polygon_soup.h>
#include <CGAL/Polygon_mesh_processing/repair_self_intersections.h>
#include <CGAL/Polygon_mesh_processing/stitch_borders.h>
#include <CGAL/Polygon_mesh_processing/triangulate_hole.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/boost/graph/iterator.h>
#include <algorithm>
#include <map>
#include <set>
#include <sstream>

namespace PMP = CGAL::Polygon_mesh_processing;
using Point = CGAL::Exact_predicates_inexact_constructions_kernel::Point_3;
using Surface = CGAL::Surface_mesh<Point>;

// PMP::triangulate_hole itself handles large boundary loops; this is only a sanity
// cap. It used to be 64, which silently skipped every real hole in print models.
constexpr std::size_t kMaxHoleEdges = 4096;

// CGAL's default is seven internal passes, which leaves a residual on deeply
// folded print models (measured: 124 self-intersections down to 7 over six calls).
// Give one call a larger budget instead of paying for repeated tool calls.
constexpr int kSelfIntersectionPasses = 20;

// Why a soup is rejected, so the caller can act instead of guessing.
static std::string soup_problems(const std::vector<std::vector<std::size_t>>& faces) {
    std::set<std::vector<std::size_t>> unique_faces;
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> edges;
    std::size_t degenerate = 0;
    for (const auto& face : faces) {
        if (face.size() < 3) {
            ++degenerate;
            continue;
        }
        std::set<std::size_t> distinct(face.begin(), face.end());
        if (distinct.size() != face.size()) {
            ++degenerate;
        }
        std::vector<std::size_t> sorted(face.begin(), face.end());
        std::sort(sorted.begin(), sorted.end());
        unique_faces.insert(sorted);
        for (std::size_t i = 0; i < sorted.size(); ++i) {
            const auto a = sorted[i];
            const auto b = sorted[(i + 1) % sorted.size()];
            if (a != b) {
                ++edges[{a, b}];
            }
        }
    }
    std::size_t non_manifold = 0;
    for (const auto& entry : edges) {
        if (entry.second > 2) {
            ++non_manifold;
        }
    }
    std::ostringstream message;
    message << "faces=" << faces.size() << " duplicates=" << (faces.size() - unique_faces.size())
            << " degenerate=" << degenerate << " non_manifold_edges=" << non_manifold;
    return message.str();
}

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
    } else if (action == "cgal_orient_soup") {
        // Expose orientation by itself so a recipe can inspect, split or stitch
        // afterward without the combined soup tool welding the vertices first.
        PMP::orient_polygon_soup(points, faces);
    } else if (action == "cgal_duplicate_nonmanifold") {
        // Split shared edges so each sheet owns its own copy, then re-orient: a
        // print model can have several surfaces glued along one edge.
        PMP::repair_polygon_soup(points, faces);
        PMP::duplicate_non_manifold_edges_in_polygon_soup(points, faces);
        PMP::orient_polygon_soup(points, faces);
    } else if (action == "cgal_remove_self_intersections") {
        // CGAL splits the intersection curves on a polygon mesh, so the soup has to
        // be cleaned into one first. Repairing also drops the duplicate faces that
        // print models routinely carry.
        PMP::repair_polygon_soup(points, faces);
        PMP::orient_polygon_soup(points, faces);
    }
    if (!PMP::is_polygon_soup_a_polygon_mesh(faces)) {
        throw std::runtime_error("CGAL requires a consistently oriented polygon mesh (" +
                                 soup_problems(faces) + ")");
    }
    Surface mesh;
    PMP::polygon_soup_to_polygon_mesh(points, faces, mesh);
    if (action == "cgal_repair_soup" || action == "cgal_stitch_borders") {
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
    } else if (action == "cgal_duplicate_nonmanifold") {
        PMP::duplicate_non_manifold_vertices(mesh);
        PMP::stitch_borders(mesh);
    } else if (action == "cgal_remove_self_intersections") {
        // Splits the surface along its self-intersection curves and rebuilds the
        // affected patches. Experimental in CGAL but the only thing available for
        // non-coplanar intersections.
        PMP::experimental::remove_self_intersections(
            mesh.faces(), mesh,
            CGAL::parameters::number_of_iterations(kSelfIntersectionPasses));
    } else if (action != "cgal_orient_soup") {
        throw std::runtime_error("Unknown CGAL operation");
    }
    if ((action == "cgal_orient_soup" || action == "cgal_stitch_borders")
        && mesh.number_of_faces() != input.faces.size()) {
        throw std::runtime_error("CGAL orientation and stitching must preserve the triangle count");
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

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--capabilities") {
        std::cout << "cgal_repair_soup cgal_orient_soup cgal_stitch_borders cgal_fill_holes "
                     "cgal_duplicate_nonmanifold cgal_remove_self_intersections\n";
        return 0;
    }
    return worker_main(argc, argv, repair);
}
