from pathlib import Path
import jpype
import orekit_jpype as orekit

# 1. Start the JVM BEFORE importing pyhelpers or any org.orekit / java modules
if not jpype.isJVMStarted():
    orekit.initVM()

# 2. Now safe to import pyhelpers and load orekit-data.zip
from orekit_jpype.pyhelpers import setup_orekit_curdir

OREKIT_DATA_PATH = Path(__file__).resolve().parents[2] / "orekit-data"
setup_orekit_curdir(str(OREKIT_DATA_PATH))

from org.orekit.frames import FramesFactory, LOFType
from org.orekit.utils import IERSConventions, Constants
from org.orekit.attitudes import LofOffset
from org.orekit.time import TimeScalesFactory

EARTH_FLATTENING = Constants.WGS84_EARTH_FLATTENING
EARTH_RADIUS = Constants.WGS84_EARTH_EQUATORIAL_RADIUS
MOON_EQUATORIAL_RADIUS = Constants.MOON_EQUATORIAL_RADIUS
MU = Constants.WGS84_EARTH_MU
ITRF = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
UTC = TimeScalesFactory.getUTC()
INERTIAL_FRAME = FramesFactory.getEME2000()
ATTITUDE = LofOffset(INERTIAL_FRAME, LOFType.LVLH)
MEME = FramesFactory.getMOD(IERSConventions.IERS_2010)