from negpy.domain.interfaces import PipelineContext
from negpy.domain.types import ImageBuffer
from negpy.features.altprocess.models import AltProcess
from negpy.features.exposure.models import ExposureConfig
from negpy.features.exposure.papers import effective_constants, effective_paper_profile
from negpy.features.process.models import ProcessConfig
from negpy.features.process.path import RenderPath, render_path
from negpy.features.toning.models import ToningConfig
from negpy.features.toning.logic import apply_chemical_toning, apply_split_toning


def compensated_black(process: ProcessConfig, exposure: ExposureConfig, alt_process: str) -> float:
    """The paper black that black point compensation mapped to 0 on the print the baths get.
    0 for a slide, which has no paper, and after an alternative process, which prints the
    paper's own densities."""
    if exposure.paper_black or alt_process != AltProcess.NONE or render_path(process) is not RenderPath.PRINT:
        return 0.0
    paper = effective_paper_profile(exposure.paper_profile, process.process_mode)
    return 10.0 ** -float(effective_constants(paper)["d_max"])


class ToningProcessor:
    def __init__(self, config: ToningConfig, alt_process: str = AltProcess.NONE, mono: bool = False, black: float = 0.0):
        self.config = config
        self.alt_process = alt_process
        self.mono = mono
        self.black = black

    def process(self, image: ImageBuffer, context: PipelineContext) -> ImageBuffer:
        img = image

        # A cyanotype holds no silver, so none of the six baths have anything to react with.
        # Split toning is a dye stain and still applies.
        if self.mono and self.alt_process != AltProcess.CYANOTYPE:
            img = apply_chemical_toning(
                img,
                selenium_strength=self.config.selenium_strength,
                sepia_strength=self.config.sepia_strength,
                gold_strength=self.config.gold_strength,
                blue_strength=self.config.blue_strength,
                copper_strength=self.config.copper_strength,
                vanadium_strength=self.config.vanadium_strength,
                lith_active=self.alt_process == AltProcess.LITH,
                black=self.black,
            )

        img = apply_split_toning(
            img,
            shadow_hue=self.config.shadow_tint_hue,
            shadow_strength=self.config.shadow_tint_strength,
            highlight_hue=self.config.highlight_tint_hue,
            highlight_strength=self.config.highlight_tint_strength,
        )

        return img
