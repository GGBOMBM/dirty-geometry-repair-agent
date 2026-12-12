#pragma once

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct MeshData {
    using Point = std::array<double, 3>;
    using Face = std::array<std::size_t, 3>;
    std::vector<Point> points;
    std::vector<Face> faces;
};

inline MeshData read_mesh() {
    std::string magic;
    std::size_t vertices, triangles;
    if (!(std::cin >> magic >> vertices >> triangles) || magic != "mesh-repair-v1"
        || vertices == 0 || triangles == 0 || vertices > 10000000 || triangles > 20000000) {
        throw std::runtime_error("Invalid mesh header");
    }
    MeshData mesh;
    mesh.points.resize(vertices);
    mesh.faces.resize(triangles);
    for (auto& point : mesh.points) {
        for (double& coordinate : point) {
            if (!(std::cin >> coordinate) || !std::isfinite(coordinate)) {
                throw std::runtime_error("Invalid vertex coordinate");
            }
        }
    }
    for (auto& face : mesh.faces) {
        for (auto& index : face) {
            if (!(std::cin >> index) || index >= vertices) {
                throw std::runtime_error("Invalid triangle index");
            }
        }
    }
    return mesh;
}

inline void write_mesh(const MeshData& mesh) {
    if (mesh.points.empty() || mesh.faces.empty()) {
        throw std::runtime_error("Repair produced an empty surface");
    }
    std::cout << "mesh-repair-v1 " << mesh.points.size() << ' ' << mesh.faces.size() << '\n'
              << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& point : mesh.points) {
        std::cout << point[0] << ' ' << point[1] << ' ' << point[2] << '\n';
    }
    for (const auto& face : mesh.faces) {
        std::cout << face[0] << ' ' << face[1] << ' ' << face[2] << '\n';
    }
}

template<typename Operation>
int worker_main(int argc, char** argv, Operation repair) {
    try {
        if (argc != 2) {
            throw std::runtime_error("One operation name is required");
        }
        write_mesh(repair(read_mesh(), std::string(argv[1])));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
    } catch (...) {
        std::cerr << "Native geometry operation failed\n";
    }
    return 1;
}
