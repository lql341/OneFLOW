/*---------------------------------------------------------------------------*\
    OneFLOW - LargeScale Multiphysics Scientific Simulation Environment
    Copyright (C) 2017-2026 He Xin and the OneFLOW contributors.
-------------------------------------------------------------------------------
License
    This file is part of OneFLOW.

    OneFLOW is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OneFLOW is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OneFLOW.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

#include "NsRhs.h"
#include "StageProfiler.h"
#include "UNsBcSolver.h"
#include "Zone.h"
#include "DataBase.h"
#include "Iteration.h"
#include "NsCom.h"
#include "UCom.h"
#include "UNsCom.h"
#include "UnsGrid.h"
#include "NsIdx.h"
#include "SolverDef.h"
#include "BcRecord.h"
#include "UNsInvFlux.h"
#include "UNsVisFlux.h"
#include "UNsUnsteady.h"
#include "Ctrl.h"
#include "FieldWrap.h"
#include "HipProductionPolicy.h"
#include "Parallel.h"
#include "ZoneState.h"
#ifdef ONEFLOW_ENABLE_HIP
#include "HipFluxBackend.h"
#endif

#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <vector>


BeginNameSpace( ONEFLOW )

void NsRhs::UpdateResiduals()
{
	NsCalcRHS();
}

void NsCalcBc()
{
	auto uNsBcSolver = std::make_unique<UNsBcSolver>();
	uNsBcSolver->Init();
	uNsBcSolver->CalcBc();
}

void NsCalcBcDebug( const std::string & title )
{
	std::cout << title << "\n";
	auto uNsBcSolver = std::make_unique<UNsBcSolver>();
	uNsBcSolver->Init();
	uNsBcSolver->CalcBc();

}

void NsCalcGamaT( int flag )
{
	ug.Init();
	unsf.Init();
	ug.SetStEd(flag);

	if ( nscom.chemModel == 1 )
	{
	}
	else
	{
		Real oamw = one;
		Real * density = ( * unsf.q )[ IDX::IR ].data();
		Real * pressure = ( * unsf.q )[ IDX::IP ].data();
		Real * gama = ( * unsf.gama )[ 0 ].data();
		// Inviscid three-equation configurations set nTModel=0 and
		// consequently allocate no temperature components.  Gamma is still
		// required by the flux path, but there is no temperature field to
		// populate in that case.
		Real * temperature = nullptr;
		if ( nscom.nTModel > IDX::ITT && unsf.tempr != nullptr
		     && unsf.tempr->GetNEqu() > IDX::ITT )
		{
			temperature = ( * unsf.tempr )[ IDX::ITT ].data();
		}
		for ( int cId = ug.ist; cId < ug.ied; ++ cId )
		{
			gama[ cId ] = nscom.gama_ref;
			if ( temperature != nullptr )
			{
				temperature[ cId ] =
					pressure[ cId ] /
					( nscom.statecoef * density[ cId ] * oamw );
			}
		}
	}
}

void NsRefreshHostStateMirror()
{
#ifdef ONEFLOW_ENABLE_HIP
    if ( ! HipProductionBackendSelected() ) return;
    UnsGrid * grid = Zone::GetUnsGrid();
    if ( grid == nullptr ) return;
    MRField * q = GetFieldPointer< MRField >( grid, "q" );
    if ( q == nullptr ) return;
    const int nEquations = static_cast< int >( q->GetNEqu() );
    if ( nEquations <= 0 || nEquations > 5 ) return;
    ug.Init();
    const int nCells = ug.nCells;
    const int nGhostCells = ug.nTCell - nCells;
    Real * components[ 5 ] = {};
    for ( int equation = 0; equation < nEquations; ++ equation )
        components[ equation ] = ( * q )[ equation ].data();
    if ( ! HipFluxBackend::Shared().RefreshHostPrimitiveState(
             grid, nCells, nGhostCells, nEquations, components ) )
    {
        return;
    }
    // The host-only derived fields (constant gamma, temperature) were skipped
    // while the device owned q; rebuild them from the refreshed mirror so the
    // restart/visualization output is self-consistent.
    NsCalcGamaT( F_INNER );
    if ( nGhostCells > 0 ) NsCalcGamaT( F_GHOST );
#else
    return;
#endif
}

bool NsDeviceAuthoritativeFlowEnabled()
{
#ifdef ONEFLOW_ENABLE_HIP
    return HipProductionBackendSelected()
        && HipDeviceAuthoritativeStateEnabled();
#else
    return false;
#endif
}

void NsMirrorHostBoundaryState()
{
#ifdef ONEFLOW_ENABLE_HIP
    if ( ! HipDeviceAuthoritativeStateEnabled() ) return;
    if ( ! HipBoundaryStateMirrorEnabled() ) return;
    UnsGrid * grid = Zone::GetUnsGrid();
    if ( grid == nullptr || grid->nBFaces <= 0 ) return;
    MRField * q = GetFieldPointer< MRField >( grid, "q" );
    if ( q == nullptr ) return;
    const int nEquations = static_cast< int >( q->GetNEqu() );
    if ( nEquations <= 0 || nEquations > 5 ) return;
    ug.Init();
    if ( ug.lcf == nullptr ) return;
    Real * components[ 5 ] = {};
    for ( int equation = 0; equation < nEquations; ++ equation )
        components[ equation ] = ( * q )[ equation ].data();
    // Every boundary face's owner cell is a superset of the wall-adjacent cells
    // the force/coefficient readers use.  Duplicate ids are harmless (the
    // same value is written twice) and avoid a sort on the per-step path.
    HipFluxBackend::Shared().MirrorPrimitiveCellsToHost(
        grid, nEquations, ug.lcf->data(), grid->nBFaces, components );
#else
    return;
#endif
}

void NsTraceZeroGhostCensus( const char * tag )
{
    static const int limit = []
    {
        if ( std::getenv( "ONEFLOW_TRACE_POINTS" ) == nullptr ) return -1;
        const char * value = std::getenv( "ONEFLOW_TRACE_MAX_STEPS" );
        return ( value != nullptr && value[ 0 ] != '\0' )
            ? std::atoi( value ) : 16;
    }();
    if ( limit < 0 || Iteration::outerSteps > limit ) return;

    UnsGrid * grid = Zone::GetUnsGrid();
    if ( grid == nullptr ) return;
    ug.Init();
    unsf.Init();
    if ( unsf.q == nullptr || unsf.gama == nullptr
         || unsf.visl == nullptr || unsf.vist == nullptr ) return;
    const int nCells = ug.nCells;
    const int nTCell = ug.nTCell;
    if ( nTCell <= nCells ) return;

    // Boundary ghosts of this grid, cached for the grid lifetime: a ghost is
    // "boundary" when it is the ghost side of a face listed in a BC region.
    static std::map< const void *, std::vector< char > > boundaryGhost;
    std::vector< char > & isBoundary = boundaryGhost[ grid ];
    if ( static_cast< int >( isBoundary.size() ) != nTCell
         && ug.bcRecord != nullptr && ug.lcf != nullptr && ug.rcf != nullptr )
    {
        isBoundary.assign( static_cast< std::size_t >( nTCell ), 0 );
        const BcInfo * bcInfo = ug.bcRecord->GetBcInfo();
        for ( std::size_t ir = 0; ir < bcInfo->bcFace.size(); ++ ir )
        {
            for ( int fId : bcInfo->bcFace[ ir ] )
            {
                if ( fId < 0 || fId >= ug.nFaces ) continue;
                for ( int c : { ( * ug.lcf )[ fId ], ( * ug.rcf )[ fId ] } )
                {
                    if ( c >= nCells && c < nTCell ) isBoundary[ c ] = 1;
                }
            }
        }
    }

    int gammaZero = 0, gammaZeroBoundary = 0, gammaZeroInterface = 0;
    int gammaZeroRhoZero = 0, rhoZero = 0, viscousZero = 0;
    int firstGammaZero = nTCell, lastGammaZero = -1;
    int boundaryGhosts = 0;
    for ( int c = nCells; c < nTCell; ++ c )
    {
        boundaryGhosts += isBoundary[ c ];
        const bool g0 = ( * unsf.gama )[ 0 ][ c ] == 0.0;
        const bool r0 = ( * unsf.q )[ IDX::IR ][ c ] == 0.0;
        const bool v0 = ( * unsf.visl )[ 0 ][ c ] == 0.0
            && ( * unsf.vist )[ 0 ][ c ] == 0.0;
        rhoZero += r0;
        viscousZero += v0;
        if ( ! g0 ) continue;
        ++ gammaZero;
        gammaZeroBoundary += isBoundary[ c ];
        gammaZeroInterface += ! isBoundary[ c ];
        gammaZeroRhoZero += r0;
        firstGammaZero = std::min( firstGammaZero, c );
        lastGammaZero = std::max( lastGammaZero, c );
    }
    int mirrorStale = 0;
#ifdef ONEFLOW_ENABLE_HIP
    mirrorStale = HipFluxBackend::Shared().HostMirrorStale( grid ) ? 1 : 0;
#endif
    std::cout << "TRACE_ZEROGHOST " << tag << " step=" << Iteration::outerSteps
              << " rank=" << Parallel::GetPid()
              << " zid=" << ZoneState::zid
              << " nGhost=" << ( nTCell - nCells )
              << " bcGhost=" << boundaryGhosts
              << " gama0=" << gammaZero
              << "(bc " << gammaZeroBoundary << " if " << gammaZeroInterface
              << " rho0 " << gammaZeroRhoZero
              << " ids " << firstGammaZero << "-" << lastGammaZero << ")"
              << " rho0=" << rhoZero
              << " vis0=" << viscousZero
              << " mirrorStale=" << mirrorStale
              << std::endl;
}

void NsCalcRHS()
{
    // Optional per-term residual trace (off by default): pinpoints which
    // physics term (inviscid/viscous/source) makes step2 residual differ.
    const bool rhsTrace = std::getenv( "ONEFLOW_TRACE_POINTS" ) != nullptr
        && Iteration::outerSteps <= 2;
    auto dumpRhs = [&]( const char * tag )
    {
        if ( ! rhsTrace ) return;
        static int rhsPrintCount = 0;
        if ( rhsPrintCount >= 30 ) return;
        ++rhsPrintCount;
        // The registered residual name is the solver's residualName ("res"
        // for NS).  A literal "rhs" never resolved, so the earlier form of
        // this trace was mute; the solver accessor is the stable handle.
        MRField * resF = FieldHome::GetResidualField( Zone::GetUnsGrid(), NS_SOLVER );
        if ( resF == nullptr ) return;
        std::cout << std::setprecision( 17 );
        std::cout << "TRACE_RHS " << tag << " step=" << Iteration::outerSteps
                  << " rank=" << Parallel::GetPid()
                  << " zid=" << ZoneState::zid;
        // Non-finite census after this term: attributes a NaN residual to the
        // inviscid download, the host viscous flux or the source term without
        // depending on where the probe cell is.
        int nonFinite = 0;
        int firstEquation = -1;
        int firstCell = -1;
        Real firstValue = 0.0;
        for ( int eq = 0; eq < static_cast< int >( resF->GetNEqu() ); ++eq )
        {
            const auto & values = ( * resF )[ eq ];
            for ( int c = 0; c < static_cast< int >( values.size() ); ++c )
            {
                if ( std::isfinite( values[ c ] ) ) continue;
                if ( nonFinite == 0 )
                {
                    firstEquation = eq;
                    firstCell = c;
                    firstValue = values[ c ];
                }
                ++nonFinite;
            }
        }
        std::cout << " nf_res=" << nonFinite;
        if ( nonFinite > 0 )
        {
            std::uint64_t bits = 0;
            std::memcpy( &bits, &firstValue, sizeof( firstValue ) );
            std::cout << "(first eq" << firstEquation << " cell " << firstCell
                      << ( firstCell >= ug.nCells ? " ghost" : " owned" )
                      << " = " << firstValue
                      << " bits=0x" << std::hex << bits << std::dec << ")";
        }
        // Probe row, only when the probe is inside this rank's field; the
        // default 254656 is a 1-zone id and a partition's field is shorter
        // (libstdc++ 16 asserts on the out-of-range subscript).
        const char * configured = std::getenv( "ONEFLOW_TRACE_PROBE_CELL" );
        const int probeCell = ( configured != nullptr && configured[ 0 ] != '\0' )
            ? std::atoi( configured ) : 254656;
        if ( resF->GetNEqu() > 0
             && probeCell >= 0
             && probeCell < static_cast< int >( ( * resF )[ 0 ].size() ) )
        {
            std::cout << " probe=" << probeCell;
            for ( int eq = 0; eq < 5 && eq < static_cast< int >( resF->GetNEqu() ); ++eq )
                std::cout << " r" << eq << "=" << (*resF)[eq][probeCell];
        }
        std::cout << std::endl;
    };
    {
        ScopedStageTimer timer( "rhs_inviscid" );
        NsCalcInvFlux();
    }
    dumpRhs( "AFTER_INV" );
    {
        ScopedStageTimer timer( "rhs_viscous" );
        NsCalcVisFlux();
    }
    dumpRhs( "AFTER_VIS" );
    {
        ScopedStageTimer timer( "rhs_source" );
        NsCalcSrcFlux();
    }
    dumpRhs( "AFTER_SRC" );
}


void NsCalcInvFlux()
{
    // Reuse the host-side limiter/face work buffers across RK stages.  The
    // fields are rebound in Init() for the active zone/grid, while qf1/qf2
    // and invflux retain their capacity when the topology is unchanged.
    static UNsInvFlux uNsInvFlux;
    uNsInvFlux.CalcFlux();
}

void NsCalcVisFlux()
{
	auto uNsVisFlux = std::make_unique<UNsVisFlux>();
	uNsVisFlux->CalcFlux();
}

void NsCalcSrcFlux()
{
	if (nscom.chemModel == 1)
	{
		NsCalcChemSrc();
	}

	NsCalcTurbEnergy();

	//dual time step source
	if ( ctrl.idualtime == 1 )
	{
		NsCalcDualTimeStepSrc();
	}
}

void NsCalcChemSrc()
{
	;
}

void NsCalcTurbEnergy()
{
	;
}

void NsCalcDualTimeStepSrc()
{
	auto unsUnsteady = std::make_unique<UNsUnsteady>();
	unsUnsteady->CalcDualTimeSrc();
}

EndNameSpace
