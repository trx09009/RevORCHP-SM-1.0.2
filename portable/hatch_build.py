"""Build the portable distribution from the shared source and model files."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class PortableBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        project = Path(self.root)
        # The source distribution carries an independent snapshot of these files.
        source = project / "source"
        if not source.is_dir():
            source = project.parent

        include = build_data["force_include"]
        package = Path("src/revorchp_sm")
        models = Path("models/portable")
        if self.target_name == "sdist":
            include[str(source / package)] = f"source/{package.as_posix()}"
            include[str(source / models)] = f"source/{models.as_posix()}"
            include[str(source / "LICENSE")] = "source/LICENSE"
        else:
            include[str(source / package)] = "revorchp_sm"
            include[str(source / models)] = "revorchp_sm/models/portable"
            include[str(source / "LICENSE")] = "revorchp_sm/LICENSE"
