"""MART Doyen diagnostics router. Includes 11-channel audit and existing typography audit."""
from fastapi import APIRouter
from .mart_doyen_11channel_routes import router as input_router
router=APIRouter()
router.include_router(input_router)
try:
    from .mart_doyen_typography_routes import router as typography_router
except ImportError:
    typography_router=None
if typography_router is not None:
    router.include_router(typography_router)

from .mart_doyen_release3_routes import router as release3_router
router.include_router(release3_router)

from .mart_doyen_page08_routes import router as page08_router
router.include_router(page08_router)

from .mart_doyen_page08_numeric_routes import router as numeric_router
router.include_router(numeric_router)

from .mart_doyen_repair_gate_routes import router as repair_gate_router
router.include_router(repair_gate_router)

from .mart_doyen_repair_gate_v2_routes import router as repair_v2_router
router.include_router(repair_v2_router)