#include "protocol.hpp"

#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakePolygon.hxx>
#include <BRepBuilderAPI_Sewing.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRepTools.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <BRep_Tool.hxx>
#include <Poly_Triangulation.hxx>
#include <ShapeFix_Shape.hxx>
#include <ShapeUpgrade_UnifySameDomain.hxx>
#include <Standard_Failure.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Wire.hxx>
#include <map>

constexpr double kSewTolerance = 2e-6;

static TopoDS_Shape sew_triangles(const MeshData& input) {
    BRepBuilderAPI_Sewing sewing(kSewTolerance);
    for (const auto& triangle : input.faces) {
        BRepBuilderAPI_MakePolygon polygon;
        for (auto index : triangle) {
            const auto& p = input.points.at(index);
            polygon.Add(gp_Pnt(p[0], p[1], p[2]));
        }
        polygon.Close();
        if (!polygon.IsDone()) {
            throw std::runtime_error("OCCT could not make a closed triangle wire");
        }
        BRepBuilderAPI_MakeFace face(polygon.Wire(), true);
        if (!face.IsDone()) {
            throw std::runtime_error("OCCT could not make a planar triangle face");
        }
        sewing.Add(face.Face());
    }
    sewing.Perform();
    const auto result = sewing.SewedShape();
    if (result.IsNull()) {
        throw std::runtime_error("OCCT returned a null shape");
    }
    return result;
}

static MeshData read_triangles(const TopoDS_Shape& result, std::size_t expected_faces) {
    TopTools_IndexedMapOfShape vertices;
    TopExp::MapShapes(result, TopAbs_VERTEX, vertices);
    MeshData mesh;
    for (int i = 1; i <= vertices.Extent(); ++i) {
        auto p = BRep_Tool::Pnt(TopoDS::Vertex(vertices(i)));
        mesh.points.push_back({p.X(), p.Y(), p.Z()});
    }
    for (TopExp_Explorer iter(result, TopAbs_FACE); iter.More(); iter.Next()) {
        const auto face = TopoDS::Face(iter.Current());
        const auto forward = TopoDS::Face(face.Oriented(TopAbs_FORWARD));
        BRepTools_WireExplorer wire(BRepTools::OuterWire(forward), forward);
        MeshData::Face triangle;
        std::size_t i = 0;
        for (; wire.More(); wire.Next()) {
            const int index = vertices.FindIndex(wire.CurrentVertex());
            if (i >= 3 || index <= 0) {
                throw std::runtime_error("Sewing changed the triangular face topology");
            }
            triangle[i++] = static_cast<std::size_t>(index - 1);
        }
        if (i != 3) {
            throw std::runtime_error("Sewing did not preserve a triangular face");
        }
        if (face.Orientation() == TopAbs_REVERSED) {
            std::swap(triangle[1], triangle[2]);
        }
        mesh.faces.push_back(triangle);
    }
    if (mesh.faces.size() != expected_faces) {
        throw std::runtime_error("Sewing changed the number of faces");
    }
    return mesh;
}

static MeshData heal_shape(const TopoDS_Shape& sewn) {
    ShapeFix_Shape fix(sewn);
    fix.SetPrecision(kSewTolerance);
    fix.SetMaxTolerance(kSewTolerance);
    fix.Perform();
    ShapeUpgrade_UnifySameDomain unify(fix.Shape(), true, true, false);
    unify.SetLinearTolerance(kSewTolerance);
    unify.Build();
    const auto healed = unify.Shape();
    if (healed.IsNull() || !BRepCheck_Analyzer(healed).IsValid()) {
        throw std::runtime_error("OCCT ShapeFix did not produce a valid BRep");
    }
    BRepMesh_IncrementalMesh mesher(healed, kSewTolerance);
    if (!mesher.IsDone()) {
        throw std::runtime_error("OCCT could not tessellate the healed BRep");
    }
    MeshData mesh;
    std::map<MeshData::Point, std::size_t> indices;
    for (TopExp_Explorer iter(healed, TopAbs_FACE); iter.More(); iter.Next()) {
        const auto face = TopoDS::Face(iter.Current());
        TopLoc_Location location;
        const auto triangles = BRep_Tool::Triangulation(face, location);
        if (triangles.IsNull() || triangles->NbTriangles() == 0) {
            throw std::runtime_error("OCCT tessellation omitted a repaired face");
        }
        std::vector<std::size_t> remap(triangles->NbNodes() + 1);
        for (int i = 1; i <= triangles->NbNodes(); ++i) {
            const auto vertex = triangles->Node(i).Transformed(location.Transformation());
            const MeshData::Point point{vertex.X(), vertex.Y(), vertex.Z()};
            const auto [entry, inserted] = indices.emplace(point, mesh.points.size());
            if (inserted) {
                mesh.points.push_back(point);
            }
            remap[i] = entry->second;
        }
        for (int i = 1; i <= triangles->NbTriangles(); ++i) {
            int a, b, c;
            triangles->Triangle(i).Get(a, b, c);
            if (face.Orientation() == TopAbs_REVERSED) {
                std::swap(b, c);
            }
            mesh.faces.push_back({remap[a], remap[b], remap[c]});
        }
    }
    return mesh;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--capabilities") {
        std::cout << "occ_sew_faces occ_shape_fix\n";
        return 0;
    }
    return worker_main(argc, argv, [](const auto& mesh, const auto& action) {
        try {
            if (action == "occ_sew_faces") {
                return read_triangles(sew_triangles(mesh), mesh.faces.size());
            }
            if (action == "occ_shape_fix") {
                return heal_shape(sew_triangles(mesh));
            }
            throw std::runtime_error("Unknown OCCT operation");
        } catch (const Standard_Failure& error) {
            throw std::runtime_error(error.GetMessageString() ? error.GetMessageString() : "OCCT error");
        }
    });
}
