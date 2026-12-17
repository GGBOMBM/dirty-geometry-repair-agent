#include "protocol.hpp"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Polygon_mesh_processing/compute_normal.h>
#include <CGAL/Polygon_mesh_processing/detect_features.h>
#include <CGAL/Polygon_mesh_processing/polygon_soup_to_polygon_mesh.h>
#include <CGAL/Polygon_mesh_processing/repair_self_intersections.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/boost/graph/iterator.h>

#include <algorithm>
#include <map>
#include <optional>
#include <set>

namespace PMP = CGAL::Polygon_mesh_processing;
using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using Surface = CGAL::Surface_mesh<Kernel::Point_3>;
using EdgeKey = std::array<MeshData::Point, 2>;
using FaceKey = std::array<MeshData::Point, 3>;

constexpr unsigned kMaxPairs = 4096;

static MeshData::Point coordinates(const Surface& mesh, Surface::Vertex_index vertex) {
    const auto& point = mesh.point(vertex);
    return {point.x(), point.y(), point.z()};
}

static EdgeKey edge_key(const Surface& mesh, Surface::Edge_index edge) {
    const auto he = mesh.halfedge(edge);
    EdgeKey key{coordinates(mesh, source(he, mesh)), coordinates(mesh, target(he, mesh))};
    std::sort(key.begin(), key.end());
    return key;
}

static FaceKey face_key(const Surface& mesh, Surface::Face_index face) {
    FaceKey key;
    std::size_t j = 0;
    for (auto v : CGAL::vertices_around_face(mesh.halfedge(face), mesh)) {
        key.at(j++) = coordinates(mesh, v);
    }
    if (j != key.size()) {
        throw std::runtime_error("Reconstruction requires triangular faces");
    }
    std::rotate(key.begin(), std::min_element(key.begin(), key.end()), key.end());
    return key;
}

static unsigned option(const char* value, unsigned minimum, unsigned maximum) {
    const std::string text(value);
    std::size_t consumed = 0;
    const auto parsed = std::stoul(text, &consumed);
    if (consumed != text.size() || parsed < minimum || parsed > maximum) {
        throw std::runtime_error("Local patch option is outside its allowed range");
    }
    return static_cast<unsigned>(parsed);
}

static MeshData rebuild_patch(const MeshData& input, unsigned rings, unsigned sharp_angle,
                              std::optional<unsigned> seed_face, bool isolated) {
    if (input.faces.size() > 100000) {
        throw std::runtime_error("Local reconstruction is limited to 100000 input faces");
    }
    std::vector<Kernel::Point_3> points;
    for (const auto& p : input.points) {
        points.emplace_back(p[0], p[1], p[2]);
    }
    if (!PMP::is_polygon_soup_a_polygon_mesh(input.faces)) {
        throw std::runtime_error("Local reconstruction requires an oriented edge-manifold triangle mesh");
    }
    Surface mesh;
    Surface::Face_index seed = Surface::null_face();
    if (seed_face) {
        if (*seed_face >= input.faces.size()) {
            throw std::runtime_error("Seed face is outside the input snapshot");
        }
        std::vector<std::pair<std::size_t, Surface::Face_index>> mapping;
        PMP::polygon_soup_to_polygon_mesh(points, input.faces, mesh,
            CGAL::parameters::polygon_to_face_output_iterator(std::back_inserter(mapping)));
        const auto match = std::find_if(mapping.begin(), mapping.end(),
            [&](const auto& entry) { return entry.first == *seed_face; });
        if (match == mapping.end()) {
            throw std::runtime_error("Seed face could not be mapped to the CGAL surface");
        }
        seed = match->second;
    } else {
        PMP::polygon_soup_to_polygon_mesh(points, input.faces, mesh);
    }

    std::vector<std::pair<Surface::Face_index, Surface::Face_index>> pairs;
    PMP::self_intersections(mesh, std::back_inserter(pairs), CGAL::parameters::maximum_number(kMaxPairs + 1));
    if (pairs.empty()) {
        throw std::runtime_error("CGAL found no intersecting faces to reconstruct");
    }
    if (pairs.size() > kMaxPairs) {
        throw std::runtime_error("Intersections exceed the local patch limit");
    }

    std::set<Surface::Face_index> region;
    for (const auto& pair : pairs) {
        if (seed_face && pair.first != seed && pair.second != seed) {
            continue;
        }
        region.insert(pair.first);
        region.insert(pair.second);
    }
    if (region.empty()) {
        throw std::runtime_error("Seed face is not in a CGAL intersection pair on this snapshot");
    }
    const auto intersecting = region;
    std::vector<Surface::Face_index> fringe(region.begin(), region.end());
    for (unsigned ring = 0; ring < rings && !fringe.empty(); ++ring) {
        std::vector<Surface::Face_index> next;
        for (auto face : fringe) {
            for (auto he : CGAL::halfedges_around_face(mesh.halfedge(face), mesh)) {
                const auto neighbor = mesh.face(mesh.opposite(he));
                if (neighbor != Surface::null_face() && region.insert(neighbor).second) {
                    next.push_back(neighbor);
                }
            }
        }
        fringe.swap(next);
    }
    if (!isolated && (region.size() >= mesh.number_of_faces()
        || region.size() > std::min<std::size_t>(4096, std::max<std::size_t>(16, mesh.number_of_faces() / 3)))) {
        throw std::runtime_error("Intersection neighborhood is too large for bounded local reconstruction");
    }

    std::multiset<FaceKey> outside;
    for (auto face : mesh.faces()) {
        if (!isolated && !region.count(face)) {
            outside.insert(face_key(mesh, face));
        }
    }
    auto sharp = mesh.add_property_map<Surface::Edge_index, bool>("e:sharp", false).first;
    PMP::detect_sharp_edges(mesh, static_cast<double>(sharp_angle), sharp);
    constexpr unsigned kBorder = 1, kPerimeter = 2, kSharp = 4;
    std::map<EdgeKey, unsigned> protected_edges;
    for (auto edge : mesh.edges()) {
        const auto left = mesh.halfedge(edge);
        const auto right = mesh.opposite(left);
        const auto left_face = mesh.face(left);
        const auto right_face = mesh.face(right);
        const bool in_left = region.count(left_face);
        const bool in_right = region.count(right_face);
        // A near-180-degree fold next to a measured intersection can be part
        // of the defect. An ordinary crease, open border or patch rim stays locked.
        const bool defect_fold = sharp[edge] && in_left && in_right
            && (intersecting.count(left_face) || intersecting.count(right_face))
            && PMP::compute_face_normal(left_face, mesh) * PMP::compute_face_normal(right_face, mesh) < -0.996194698;
        const unsigned protection = (mesh.is_border(edge) ? kBorder : 0)
            | (!isolated && in_left != in_right ? kPerimeter : 0) | (sharp[edge] && !defect_fold ? kSharp : 0);
        if (protection) {
            protected_edges[edge_key(mesh, edge)] |= protection;
        }
    }

    PMP::experimental::remove_self_intersections(
        region, mesh, CGAL::parameters::preserve_genus(true)
                          .with_dihedral_angle(static_cast<double>(sharp_angle))
                          .number_of_iterations(6));
    std::vector<std::pair<Surface::Face_index, Surface::Face_index>> remaining;
    PMP::self_intersections(mesh, std::back_inserter(remaining),
                            CGAL::parameters::maximum_number(static_cast<unsigned>(pairs.size())));
    for (auto edge : mesh.edges()) {
        protected_edges.erase(edge_key(mesh, edge));
    }
    MeshData result;
    std::map<Surface::Vertex_index, std::size_t> indices;
    for (auto vertex : mesh.vertices()) {
        indices.emplace(vertex, result.points.size());
        result.points.push_back(coordinates(mesh, vertex));
    }
    for (auto face : mesh.faces()) {
        const auto same = outside.find(face_key(mesh, face));
        if (same != outside.end()) {
            outside.erase(same);
        }
        MeshData::Face triangle;
        std::size_t j = 0;
        for (auto vertex : CGAL::vertices_around_face(mesh.halfedge(face), mesh)) {
            triangle.at(j++) = indices.at(vertex);
        }
        result.faces.push_back(triangle);
    }
    if (!protected_edges.empty() || !outside.empty()) {
        std::size_t borders = 0, perimeter = 0, sharp_edges = 0;
        for (const auto& entry : protected_edges) {
            borders += (entry.second & kBorder) != 0;
            perimeter += (entry.second & kPerimeter) != 0;
            sharp_edges += (entry.second & kSharp) != 0;
        }
        throw std::runtime_error("Local reconstruction violated protection"
            " (open_border=" + std::to_string(borders) + ", patch_perimeter=" + std::to_string(perimeter)
            + ", sharp_edge=" + std::to_string(sharp_edges) + ", outside_faces=" + std::to_string(outside.size()) + ")");
    }
    if (remaining.size() >= pairs.size()) {
        throw std::runtime_error("CGAL local reconstruction did not reduce the intersection count");
    }
    return result;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--capabilities") {
        std::cout << "cgal_rebuild_intersection_patch cgal_patch_seed_face cgal_rebuild_isolated_patch\n";
        return 0;
    }
    try {
        const std::string action = argc > 1 ? argv[1] : "";
        const bool isolated = action == "cgal_rebuild_isolated_patch";
        if ((argc != 2 && argc != 4 && argc != 5) || (!isolated && action != "cgal_rebuild_intersection_patch")
            || (isolated && argc == 5)) {
            throw std::runtime_error("Expected local patch operation with optional rings, sharp angle and seed face");
        }
        const unsigned rings = argc >= 4 ? option(argv[2], 0, 3) : 2;
        const unsigned angle = argc >= 4 ? option(argv[3], 20, 80) : 60;
        std::optional<unsigned> seed;
        if (argc == 5) {
            seed = option(argv[4], 0, 99999);
        }
        const auto input = read_mesh();
        if (isolated && input.faces.size() > 48) {
            throw std::runtime_error("Isolated reconstruction expects a compact patch of at most 48 faces");
        }
        write_mesh(rebuild_patch(input, rings, angle, seed, isolated));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    } catch (...) {
        std::cerr << "Local CGAL reconstruction failed\n";
    }
    return 1;
}
