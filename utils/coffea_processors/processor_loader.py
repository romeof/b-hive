# SPDX-FileCopyrightText: 2022-2026 The CMS Collaboration
# SPDX-License-Identifier: Apache-2.0

from utils.coffea_processors.pf_candidate_and_vertex import PFCandidateAndVertexProcessing
from utils.coffea_processors.lz4_processor import LZ4Processing 
from utils.coffea_processors.l1_processor import L1PFCandidateAndVertexProcessing 
from utils.coffea_processors.custom_selections import PairedTaggerProcessor
from utils.coffea_processors.lz4_custom_selections import LZ4_PairedTaggerProcessor
from utils.coffea_processors.nano_processor import (
    NanoPFCandidateAndVertexProcessor,
    LZ4NanoPFCandidateAndVertexProcessor,
)
class ProcessorClasses:
    PFCandidateAndVertexProcessing = "PFCandidateAndVertexProcessing" 
    LZ4Processing = "LZ4Processing" 
    L1PFCandidateAndVertexProcessing = "L1PFCandidateAndVertexProcessing"
    PairedTaggerProcessor = "PairedTaggerProcessor"
    LZ4_PairedTaggerProcessor = "LZ4_PairedTaggerProcessor"
    NanoPFCandidateAndVertexProcessor = "NanoPFCandidateAndVertexProcessor"
    LZ4NanoPFCandidateAndVertexProcessor = "LZ4NanoPFCandidateAndVertexProcessor"


def ProcessorLoader(model: str = "", *args, **kwargs):
    match model:
        case ProcessorClasses.PFCandidateAndVertexProcessing:
            return PFCandidateAndVertexProcessing(*args, **kwargs)
        case ProcessorClasses.LZ4Processing:
            return LZ4Processing(*args, **kwargs)
        case ProcessorClasses.L1PFCandidateAndVertexProcessing:
            return L1PFCandidateAndVertexProcessing(*args, **kwargs)
        case ProcessorClasses.PairedTaggerProcessor:
            return PairedTaggerProcessor(*args, **kwargs)
        case ProcessorClasses.NanoPFCandidateAndVertexProcessor:
            return NanoPFCandidateAndVertexProcessor(*args, **kwargs)
        case ProcessorClasses.LZ4NanoPFCandidateAndVertexProcessor:
            return LZ4NanoPFCandidateAndVertexProcessor(*args, **kwargs)
        case ProcessorClasses.LZ4_PairedTaggerProcessor:
            return LZ4_PairedTaggerProcessor(*args, **kwargs)
        case _:
            return PFCandidateAndVertexProcessing(*args, **kwargs) 

