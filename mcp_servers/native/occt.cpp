#include "protocol.hpp"

#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakePolygon.hxx>
#include <BRepBuilderAPI_Sewing.hxx>
#include <BRepTools.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <BRep_Tool.hxx>
#include <Standard_Failure.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Wire.hxx>

MeshData repair_triangles(const MeshData& input, const std::string& action) {
    if (action != "occ_sew_faces") {
        throw std::runtime_error("Unknown OCCT operation");
    }
    BRepBuilderAPI_Sewing sewing(2e-6);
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
    const auto& result = sewing.SewedShape();
    if (result.IsNull()) {
        throw std::runtime_error("OCCT returned a null shape");
    }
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
    if (mesh.faces.size() != input.faces.size()) {
        throw std::runtime_error("Sewing changed the number of faces");
    }
    return mesh;
}

int main(int argc, char** argv) {
    return worker_main(argc, argv, [](const auto& mesh, const auto& action) {
        try {
            return repair_triangles(mesh, action);
        } catch (const Standard_Failure& error) {
            throw std::runtime_error(error.GetMessageString() ? error.GetMessageString() : "OCCT error");
        }
    });
}
