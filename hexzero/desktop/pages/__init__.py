"""The pages of the desktop application, by name."""
from .analysis import AnalysisPage
from .arena import ArenaPage
from .overview import OverviewPage
from .play import PlayPage
from .review import ReviewPage
from .templates import TemplatesPage
from .training import TrainingPage

PAGE_CLASSES = {"overview": OverviewPage, "templates": TemplatesPage, "training": TrainingPage, "play": PlayPage,
                "arena": ArenaPage, "review": ReviewPage, "analysis": AnalysisPage}
