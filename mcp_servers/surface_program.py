"""A bounded dataflow for Planner-authored local mesh repair algorithms."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from geometry.mesh import Mesh, edges
from geometry.planar_caps import oriented_patch_rim, retriangulate
from geometry.surface_patches import coplanar_patches, intersection_pairs


PROGRAM_OPERATORS = {
    'select_coplanar': {'produces': 'patches', 'direction': ['any', 'horizontal', 'vertical', 'oblique'],
                        'max_patches': 'integer 1–8; selects connected patches touching measured intersections'},
    'extract_rims': {'input': 'patches', 'produces': 'rims with consistent manifold boundary'},
    'triangulate': {'input': 'rims', 'produces': 'edits; requires verified overlap and preserves rim and face count'},
    'merge_edits': {'inputs': '2–4 distinct edits', 'produces': 'edits; overlapping face edits are rejected'},
    'replace_faces': {'input': 'edits', 'produces': 'mesh; must be the last step'},
}
PROGRAM_FAILURES = {
    'mesh_limit': 'The surface program input exceeds 100,000 faces.',
    'no_selected_patches': 'The selected direction and scope found no connected patch touching the sampled intersections.',
    'no_valid_rims': 'Selected patches did not have a consistently oriented manifold rim.',
    'no_verified_retriangulation': 'The selected rims did not produce a validated patch with preserved boundary and face count.',
    'overlapping_edits': 'Two program branches edit at least one of the same faces. Narrow or merge the selections.',
}


class SurfaceProgramRejected(ValueError):
    def __init__(self, code):
        self.code = code
        super().__init__(PROGRAM_FAILURES[code])

Name = Annotated[str, StringConstraints(pattern=r'^[a-z][a-z0-9_]{0,23}$')]


class Instruction(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    id: Name


class Select(Instruction):
    op: Literal['select_coplanar']
    direction: Literal['any', 'horizontal', 'vertical', 'oblique']
    max_patches: Annotated[int, Field(ge=1, le=8)]


class Rim(Instruction):
    op: Literal['extract_rims']
    source: Name


class Triangulate(Instruction):
    op: Literal['triangulate']
    source: Name


class Merge(Instruction):
    op: Literal['merge_edits']
    sources: Annotated[list[Name], Field(min_length=2, max_length=4)]


class Replace(Instruction):
    op: Literal['replace_faces']
    source: Name


Operation = Annotated[Select | Rim | Triangulate | Merge | Replace, Field(discriminator='op')]


class ProgramInput(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    program: Annotated[list[Operation], Field(min_length=4, max_length=10)]


@dataclass(frozen=True)
class SurfaceProgram:
    instructions: tuple[Operation, ...]
    name: str
    version: str

    @classmethod
    def parse(cls, value):
        try:
            instructions = ProgramInput.model_validate(value).program
        except ValueError as exc:
            raise ValueError('Invalid surface program fields or instruction count') from exc
        if not isinstance(instructions[-1], Replace) or any(isinstance(step, Replace) for step in instructions[:-1]):
            raise ValueError('A surface program must end in exactly one replace_faces instruction')
        types, dependencies = {}, {}
        for step in instructions:
            if step.id in types:
                raise ValueError('Surface program instruction IDs must be unique')
            if isinstance(step, Select):
                sources, expected, output = [], None, 'patches'
            elif isinstance(step, Rim):
                sources, expected, output = [step.source], 'patches', 'rims'
            elif isinstance(step, Triangulate):
                sources, expected, output = [step.source], 'rims', 'edits'
            elif isinstance(step, Merge):
                sources, expected, output = step.sources, 'edits', 'edits'
            else:
                sources, expected, output = [step.source], 'edits', 'mesh'
            if len(set(sources)) != len(sources) or any(types.get(source) != expected for source in sources):
                raise ValueError('Surface program reference has the wrong type or order')
            dependencies[step.id] = sources
            types[step.id] = output
        used = {instructions[-1].id}
        for step in reversed(instructions):
            if step.id in used:
                used.update(dependencies[step.id])
        if len(used) != len(instructions):
            raise ValueError('Every surface program instruction must contribute to its result')
        # Model-chosen variable names carry no repair semantics. Normalize them before versioning.
        prefixes = {Select: 'p', Rim: 'r', Triangulate: 't', Merge: 'm', Replace: 'out'}
        counts, names, payload = {}, {}, []
        for step in instructions:
            prefix = prefixes[type(step)]
            count = counts.get(prefix, 0) + 1
            counts[prefix] = count
            names[step.id] = prefix if count == 1 else f'{prefix}{count}'
            data = step.model_dump()
            data['id'] = names[step.id]
            if 'source' in data:
                data['source'] = names[data['source']]
            if 'sources' in data:
                data['sources'] = [names[source] for source in data['sources']]
            payload.append(data)
        libraries = [version(lib) for lib in ('numpy', 'scipy', 'libigl', 'mapbox-earcut', 'shapely')]
        digest = sha256(json.dumps(['surface-program-v1', payload, libraries], sort_keys=True).encode()).hexdigest()
        canonical = ProgramInput.model_validate({'program': payload}).program
        return cls(tuple(canonical), f'ext_{digest[:20]}', f'surface-program-v1:{digest}')

    def payload(self):
        return {'program': [step.model_dump() for step in self.instructions]}

    def apply(self, mesh: Mesh) -> Mesh:
        if mesh.faces.shape[0] > 100_000:
            raise SurfaceProgramRejected('mesh_limit')
        points, incidence, pairs = mesh.normalized(), edges(mesh.faces), intersection_pairs(mesh)
        values = {}
        selected_any = rim_found = False
        for step in self.instructions:
            if isinstance(step, Select):
                result = coplanar_patches(mesh, points, incidence, pairs, step.direction, step.max_patches)
                selected_any |= bool(result)
            elif isinstance(step, Rim):
                result = [(patch, rim) for patch in values[step.source]
                          if (rim := oriented_patch_rim(mesh.faces[patch.faces], incidence)) is not None]
                rim_found |= bool(result)
            elif isinstance(step, Triangulate):
                result = [(patch.faces, replacement) for patch, rim in values[step.source]
                          if (replacement := retriangulate(patch.coordinates(points), mesh.faces[patch.faces], rim))
                          is not None]
            elif isinstance(step, Merge):
                result = [edit for source in step.sources for edit in values[source]]
            else:
                updates = values[step.source]
                if not updates:
                    code = ('no_verified_retriangulation' if rim_found else
                            'no_valid_rims' if selected_any else 'no_selected_patches')
                    raise SurfaceProgramRejected(code)
                used = [face for ids, _ in updates for face in ids]
                if len(used) != len(set(used)):
                    raise SurfaceProgramRejected('overlapping_edits')
                faces = mesh.faces.copy()
                for ids, replacement in updates:
                    faces[ids] = replacement
                return Mesh(mesh.points, faces)
            values[step.id] = result
        raise ValueError('Surface program has no output')
