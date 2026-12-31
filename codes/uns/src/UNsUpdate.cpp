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

#include "UNsUpdate.h"
#include "UCom.h"
#include "NsCom.h"
#include "UNsCom.h"
#include "NsIdx.h"
#include "Zone.h"
#include "ZoneState.h"
#include "HXMath.h"
#include "Iteration.h"
#include "GridState.h"
#include "SolverDef.h"
#include "AccelViews.h"
#include "AccelRuntime.h"
#include "HipProductionPolicy.h"
#include "Ctrl.h"
#include "NsRhs.h"
#include "Parallel.h"
#include "DataBase.h"
#include "FieldWrap.h"
#include "UnsGrid.h"
#include "Task.h"
#include "TaskState.h"
#include "CmxTaskNames.h"
#include "SolverState.h"
#ifdef ONEFLOW_ENABLE_HIP
#include "HipFluxBackend.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>


BeginNameSpace( ONEFLOW )

namespace
{

std::string RankAwareTracePath( const char * configured )
{
    std::string path( configured == nullptr ? "" : configured );
    const std::string token( "%r" );
    const char * rank = nullptr;
    const char * rankNames[] = {
        "OMPI_COMM_WORLD_RANK", "MV2_COMM_WORLD_RANK", "SLURM_PROCID" };
    for ( const char * name : rankNames )
    {
        const char * value = std::getenv( name );
        if ( value != nullptr && value[ 0 ] != '\0' )
        {
            rank = value;
            break;
        }
    }
    const std::string fallback = std::to_string( Parallel::GetPid() );
    if ( rank == nullptr ) rank = fallback.c_str();
    const std::string rankValue( rank );
    std::size_t tokenPos = path.find( token );
    while ( tokenPos != std::string::npos )
    {
        path.replace( tokenPos, token.size(), rankValue );
        tokenPos = path.find( token, tokenPos + rankValue.size() );
    }
    return path;
}

void AppendStateStageTrace(
    const char * path,
    std::uint32_t sequence,
    std::uint64_t nItems,
    std::uint32_t nEquations,
    const MRField & field )
{
    std::ofstream output( path, std::ios::binary | std::ios::app );
    if ( ! output )
    {
        throw std::runtime_error( "cannot open UNs stage trace file" );
    }

    const char magic[ 8 ] = "OFSTG01";
    const std::uint32_t kind = 3;
    const std::int32_t outerStep = Iteration::outerSteps;
    const std::int32_t gridLevel = GridState::gridLevel;
    const std::uint32_t nArrays = 1;
    output.write( magic, sizeof( magic ) );
    output.write(
        reinterpret_cast< const char * >( & kind ), sizeof( kind ) );
    output.write(
        reinterpret_cast< const char * >( & sequence ), sizeof( sequence ) );
    output.write(
        reinterpret_cast< const char * >( & outerStep ), sizeof( outerStep ) );
    output.write(
        reinterpret_cast< const char * >( & gridLevel ), sizeof( gridLevel ) );
    output.write(
        reinterpret_cast< const char * >( & nEquations ),
        sizeof( nEquations ) );
    output.write(
        reinterpret_cast< const char * >( & nArrays ), sizeof( nArrays ) );
    output.write(
        reinterpret_cast< const char * >( & nItems ), sizeof( nItems ) );

    if ( field.GetNEqu() < nEquations )
    {
        throw std::runtime_error(
            "UNs state trace field has an invalid equation extent" );
    }
    for ( std::uint32_t equation = 0;
          equation < nEquations; ++ equation )
    {
        const auto & values = field[ equation ];
        if ( values.size() < nItems )
        {
            throw std::runtime_error(
                "UNs state trace field has an invalid cell extent" );
        }
        output.write(
            reinterpret_cast< const char * >( values.data() ),
            static_cast< std::streamsize >( nItems * sizeof( Real ) ) );
    }
    if ( ! output )
    {
        throw std::runtime_error( "failed while writing UNs state trace" );
    }
}

// ---- ONEFLOW_TRACE_POINTS diagnostics of the host state update -----------
// Off by default.  Everything below only reads; the state update never
// depends on it.  The former branch was gated to `outerSteps <= 2` with a
// fixed probe cell and a total of 8 lines, so it could not see the 8-zone
// flagship, whose residual turns -nan from step 3.  The gate now follows the
// step, and every line carries rank and zone so the 8-rank interleaved log
// stays attributable.

int TraceStepLimit()
{
    static const int limit = []
    {
        const char * value = std::getenv( "ONEFLOW_TRACE_MAX_STEPS" );
        return ( value != nullptr && value[ 0 ] != '\0' )
            ? std::atoi( value ) : 16;
    }();
    return limit;
}

// Default is the 1-zone probe cell.  With a partition every rank's extent is
// far smaller, so callers set ONEFLOW_TRACE_PROBE_CELL; the reader below also
// refuses to index past a field rather than reading unowned memory.
int TraceProbeCell()
{
    static const int cell = []
    {
        const char * value = std::getenv( "ONEFLOW_TRACE_PROBE_CELL" );
        return ( value != nullptr && value[ 0 ] != '\0' )
            ? std::atoi( value ) : 254656;
    }();
    return cell;
}

// Raw bit pattern of a non-finite value.  The x86 host produces the default
// QNaN with the sign bit set (printed as -nan) while the DCU default NaN has
// a different pattern, so the bits tell where the NaN was born once a value
// has propagated through a few arithmetic operations.
std::uint64_t ValueBits( Real value )
{
    std::uint64_t bits = 0;
    std::memcpy( &bits, &value, sizeof( value ) );
    return bits;
}

struct NonFiniteScan
{
    int count = 0;
    int equation = -1;
    int cell = -1;
    Real value = 0.0;
};

NonFiniteScan ScanNonFinite( const MRField * field )
{
    NonFiniteScan scan;
    if ( field == nullptr ) return scan;
    const int nEquations = static_cast< int >( field->GetNEqu() );
    for ( int equation = 0; equation < nEquations; ++ equation )
    {
        const auto & values = ( * field )[ equation ];
        const int n = static_cast< int >( values.size() );
        for ( int cell = 0; cell < n; ++ cell )
        {
            if ( std::isfinite( values[ cell ] ) ) continue;
            if ( scan.count == 0 )
            {
                scan.equation = equation;
                scan.cell = cell;
                scan.value = values[ cell ];
            }
            ++ scan.count;
        }
    }
    return scan;
}

int FieldExtent( const MRField * field )
{
    if ( field == nullptr || field->GetNEqu() == 0 ) return 0;
    return static_cast< int >( ( * field )[ 0 ].size() );
}

// One cell row of a field as " name[v0,v1,...]", with the bit pattern appended
// to a non-finite value.  Each equation extent is checked before the
// subscript: libstdc++ 16 asserts on an out-of-range operator[].
void PrintCellRow(
    const char * name, const MRField * field, int maxEquations, int cell )
{
    if ( field == nullptr || cell < 0 ) return;
    const int nEquations = std::min(
        maxEquations, static_cast< int >( field->GetNEqu() ) );
    int printed = 0;
    for ( int equation = 0; equation < nEquations; ++ equation )
    {
        const auto & values = ( * field )[ equation ];
        if ( cell >= static_cast< int >( values.size() ) ) break;
        if ( printed == 0 ) std::cout << " " << name << "[";
        else std::cout << ",";
        const Real value = values[ cell ];
        std::cout << value;
        if ( ! std::isfinite( value ) )
            std::cout << "/0x" << std::hex << ValueBits( value ) << std::dec;
        ++ printed;
    }
    if ( printed > 0 ) std::cout << "]";
}

void PrintNonFiniteScan(
    const char * name, const MRField * field, int nCells )
{
    // An absent field prints as "?" so it is never mistaken for a finite one.
    if ( field == nullptr )
    {
        std::cout << " nf_" << name << "=?";
        return;
    }
    const NonFiniteScan scan = ScanNonFinite( field );
    std::cout << " nf_" << name << "=" << scan.count;
    if ( scan.count == 0 ) return;
    std::cout << "(first eq" << scan.equation << " cell " << scan.cell
              << ( scan.cell >= nCells ? " ghost" : " owned" )
              << " = " << scan.value
              << " bits=0x" << std::hex << ValueBits( scan.value ) << std::dec
              << ")";
}

// Field by registered name on the active grid (system/ns/alloc, system/turb/alloc).
MRField * TraceField( const char * name )
{
    return GetFieldPointer< MRField >( Zone::GetUnsGrid(), name );
}

// The host residual the LU-SGS sweep reads.  Its registered name is the
// solver's residualName ("res" for NS); a literal "rhs" never resolves.
MRField * TraceResidualField()
{
    return FieldHome::GetResidualField( Zone::GetUnsGrid(), NS_SOLVER );
}

// Every field the host LU-SGS -> update chain reads, in the order the chain
// consumes them: state, increment, residual, the gradients the host viscous
// flux and the viscous spectral radius read, the viscosities, the spectral
// radii, and the SA state coupled through vist.  The census is what separates
// "NaN arrived with dq" from "NaN appeared in q during the device round trip"
// and from "NaN was created by q0 + dq inside the loop" (the post-loop line).
void DumpNonFiniteCensus()
{
    const int nCells = ug.nCells;
    PrintNonFiniteScan( "q", unsf.q, nCells );
    PrintNonFiniteScan( "dq", unsf.dq, nCells );
    PrintNonFiniteScan( "res", TraceResidualField(), nCells );
    PrintNonFiniteScan( "dqdx", TraceField( "dqdx" ), nCells );
    PrintNonFiniteScan( "dqdy", TraceField( "dqdy" ), nCells );
    PrintNonFiniteScan( "dqdz", TraceField( "dqdz" ), nCells );
    PrintNonFiniteScan( "gama", unsf.gama, nCells );
    PrintNonFiniteScan( "timestep", unsf.timestep, nCells );
    PrintNonFiniteScan( "invsr", TraceField( "invsr" ), nCells );
    PrintNonFiniteScan( "vissr", TraceField( "vissr" ), nCells );
    PrintNonFiniteScan( "impsr", TraceField( "impsr" ), nCells );
    PrintNonFiniteScan( "visl", TraceField( "visl" ), nCells );
    PrintNonFiniteScan( "vist", TraceField( "vist" ), nCells );
    PrintNonFiniteScan( "tempr", TraceField( "tempr" ), nCells );
    PrintNonFiniteScan( "bc_q", TraceField( "bc_q" ), nCells );
    PrintNonFiniteScan( "bcdqdx", TraceField( "bcdqdx" ), nCells );
    PrintNonFiniteScan( "turbq", TraceField( "turbq" ), nCells );
    PrintNonFiniteScan( "turbdq", TraceField( "turbdq" ), nCells );
    PrintNonFiniteScan( "turbres", TraceField( "turbres" ), nCells );
    PrintNonFiniteScan( "turbdqdx", TraceField( "turbdqdx" ), nCells );
    PrintNonFiniteScan( "turbimpsr", TraceField( "turbimpsr" ), nCells );
}

// One trace line: header, optional probe row, then the non-finite census of
// every field the host update chain reads.
void DumpUpdateTraceLine( const char * tag, bool withProbe )
{
    const int nCells = ug.nCells;
    std::cout << std::setprecision( 17 );
    std::cout << tag << " step=" << Iteration::outerSteps
              << " inner=" << Iteration::innerSteps
              << " rank=" << Parallel::GetPid()
              << " zid=" << ZoneState::zid
              << " nCells=" << nCells
              << " nTCell=" << ug.nTCell
              << " lhscoef=" << ctrl.lhscoef;

    if ( withProbe )
    {
        const int probeCell = TraceProbeCell();
        if ( probeCell >= 0 )
        {
            std::cout << " probe=" << probeCell;
            PrintCellRow( "q", unsf.q, 5, probeCell );
            PrintCellRow( "dq", unsf.dq, 5, probeCell );
            PrintCellRow( "res", TraceResidualField(), 5, probeCell );
            PrintCellRow( "gama", unsf.gama, 1, probeCell );
            PrintCellRow( "timestep", unsf.timestep, 1, probeCell );
        }
    }

    DumpNonFiniteCensus();
    std::cout << std::endl;
}

// Per-equation checksum of the owned q cells, printed right after the
// post-update census.  The reduction runs serially over cells 0..nCells-1 on
// the host in BOTH arms (the viscous flagship takes the host fallback), so
// identical field bits produce identical sums, and 17 scientific digits
// round-trip a binary64.  It answers the second-deviation discriminator
// without any device download: whether the two arms' q after step 1 already
// differ and, if so, which equations moved first.  Ghost cells are excluded
// on purpose: the update writes owned cells only.
void DumpQChecksum( const char * tag )
{
    if ( unsf.q == nullptr ) return;
    const int nCells = ug.nCells;
    const int nEquations = static_cast< int >( unsf.q->GetNEqu() );

    // Keep the format change local so the sick-cell rows that follow are not
    // reformatted by this line.
    std::ios_base::fmtflags flags = std::cout.flags();
    std::streamsize precision = std::cout.precision();
    std::cout << std::scientific << std::setprecision( 17 );
    std::cout << tag << " step=" << Iteration::outerSteps
              << " inner=" << Iteration::innerSteps
              << " rank=" << Parallel::GetPid()
              << " zid=" << ZoneState::zid
              << " nCells=" << nCells;

    for ( int equation = 0; equation < nEquations; ++ equation )
    {
        const auto & values = ( * unsf.q )[ equation ];
        const int n = std::min(
            nCells, static_cast< int >( values.size() ) );
        Real sum = 0.0;
        Real absSum = 0.0;
        Real maxValue = 0.0;
        for ( int cell = 0; cell < n; ++ cell )
        {
            const Real value = values[ cell ];
            sum += value;
            absSum += std::fabs( value );
            if ( cell == 0 || value > maxValue ) maxValue = value;
        }
        std::cout << " eq" << equation << "_sum=" << sum
                  << " eq" << equation << "_abs=" << absSum
                  << " eq" << equation << "_max=" << maxValue;
    }
    std::cout << std::endl;

    std::cout.flags( flags );
    std::cout.precision( precision );
}

// Full row of the first non-finite cell, q preferred over dq, across the
// fields the chain reads.  The probe cell is arbitrary and will not be the
// sick one, so this is the row that gives the onset a location; the census
// line above already says which field.
void DumpFirstSickCell( const char * tag )
{
    const NonFiniteScan qScan = ScanNonFinite( unsf.q );
    const NonFiniteScan dqScan = ScanNonFinite( unsf.dq );
    const bool useQ = qScan.count > 0;
    if ( ! useQ && dqScan.count == 0 ) return;
    const int cell = useQ ? qScan.cell : dqScan.cell;
    const int nCells = ug.nCells;

    std::cout << std::setprecision( 17 );
    std::cout << tag << " step=" << Iteration::outerSteps
              << " rank=" << Parallel::GetPid()
              << " zid=" << ZoneState::zid
              << " cell=" << cell
              << ( cell >= nCells ? " ghost" : " owned" );
    PrintCellRow( "q", unsf.q, 5, cell );
    PrintCellRow( "dq", unsf.dq, 5, cell );
    PrintCellRow( "res", TraceResidualField(), 5, cell );
    PrintCellRow( "dqdx", TraceField( "dqdx" ), 5, cell );
    PrintCellRow( "dqdy", TraceField( "dqdy" ), 5, cell );
    PrintCellRow( "dqdz", TraceField( "dqdz" ), 5, cell );
    PrintCellRow( "gama", unsf.gama, 1, cell );
    PrintCellRow( "timestep", unsf.timestep, 1, cell );
    PrintCellRow( "invsr", TraceField( "invsr" ), 1, cell );
    PrintCellRow( "vissr", TraceField( "vissr" ), 1, cell );
    PrintCellRow( "impsr", TraceField( "impsr" ), 1, cell );
    PrintCellRow( "visl", TraceField( "visl" ), 1, cell );
    PrintCellRow( "vist", TraceField( "vist" ), 1, cell );
    PrintCellRow( "tempr", TraceField( "tempr" ), 1, cell );
    PrintCellRow( "turbq", TraceField( "turbq" ), 1, cell );
    PrintCellRow( "turbdq", TraceField( "turbdq" ), 1, cell );
    PrintCellRow( "turbres", TraceField( "turbres" ), 1, cell );
    std::cout << std::endl;
}

bool UpdateTraceRequested()
{
    return std::getenv( "ONEFLOW_TRACE_POINTS" ) != nullptr
        && Iteration::outerSteps <= TraceStepLimit();
}

}

UNsUpdate::UNsUpdate()
{
}

UNsUpdate::~UNsUpdate()
{
}

namespace
{

bool UseHipDeviceStateUpdate( int solverType )
{
    const char * feature = "ONEFLOW_ENABLE_UNS_HIP_STATE_UPDATE";
    const bool explicitRequest =
        HipProductionFeatureExplicitlyEnabled( feature );
    if ( ! HipProductionFeatureEnabled( feature ) ) return false;
    if ( solverType != NS_SOLVER )
    {
        if ( ! explicitRequest ) return false;
        throw std::runtime_error(
            "HIP state update is only supported for the NS solver" );
    }
    if ( ! HipProductionFeatureEnabled(
             "ONEFLOW_ENABLE_UNS_HIP_RECONSTRUCTION" ) )
    {
        if ( ! explicitRequest ) return false;
        throw std::runtime_error(
            "HIP state update requires HIP device reconstruction" );
    }
    if ( nscom.chemModel != 0 || nscom.nTModel != 1 )
    {
        if ( ! explicitRequest ) return false;
        throw std::runtime_error(
            "HIP state update requires a single ideal-gas temperature field" );
    }
    // No device implementation exists for the viscous/turbulence source or the
    // viscous flux, so a viscous case never produces the resident residual this
    // update consumes. Without this guard the LU-SGS + SA flagship reached the
    // update and aborted with "requires resident state and residual"; falling
    // back keeps it on the host path it already used.
    if ( vis_model.vismodel != 0 )
    {
        if ( ! explicitRequest ) return false;
        throw std::runtime_error(
            "HIP state update does not support a viscous or turbulence model" );
    }
#ifndef ONEFLOW_ENABLE_HIP
    throw std::runtime_error(
        "HIP state update was requested without HIP support" );
#else
    return true;
#endif
}

bool RetainHipStateForBoundary()
{
    return HipProductionFeatureEnabled( "ONEFLOW_ENABLE_UNS_HIP_BOUNDARY" )
        || HipProductionFeatureEnabled( "ONEFLOW_ENABLE_UNS_HIP_INTERFACE" );
}

// The device state may own the newest q for a whole RK step without a host
// mirror.  This is only valid for the steady explicit device chain: the
// dual-time path shifts the host history levels every step and the CPU oracle
// must stay authoritative, so it is excluded.
bool UseDeviceAuthoritativeHipState()
{
    return HipDeviceAuthoritativeStateEnabled()
        && HipProductionBackendSelected()
        && ctrl.startStrategy != 2;
}

// B.5: LU-SGS flow-field update on the device (UPDATE_FLOWFIELD_LUSGS).
// The request goes through the production policy: on with backend=HIP since
// 2026-12-31 (1-zone 200-step gate, CPU five-case and HIP contract), an
// explicit ONEFLOW_ENABLE_UNS_HIP_UPDATE_LUSGS=0 restores the host walk.
bool HipFlowFieldUpdateRequested()
{
    return HipProductionFeatureEnabled( "ONEFLOW_ENABLE_UNS_HIP_UPDATE_LUSGS" );
}

bool HipFlowFieldUpdateSupported()
{
#ifndef ONEFLOW_ENABLE_HIP
    return false;
#else
    AccelRuntime & runtime = AccelRuntime::Instance();
    if ( ! ( runtime.IsInitialized()
             && runtime.Backend().Kind() == AccelBackendKind::HIP ) )
    {
        return false;
    }
    // Five-equation ideal gas with a single temperature field only.  The
    // extra-equation branch of PrimToQ (nBEqu < nEqu) has no transcription,
    // and the kernel keeps the host no-op on tempr (QToPrim never writes its
    // temperature argument) which a wider nTModel would turn into a real
    // update.
    return SolverState::solverType == NS_SOLVER
        && GridState::gridLevel == 0
        && GridState::nGrids == 1
        && nscom.nEqu == 5
        && nscom.nTEqu == 5
        && nscom.nBEqu == 5
        && nscom.chemModel == 0
        && nscom.nTModel == 1
        && ug.nCells > 0
        && ug.nTCell >= ug.nCells
        && unsf.q != nullptr
        && unsf.dq != nullptr
        && unsf.gama != nullptr
        && unsf.q->GetNEqu() >= 5
        && unsf.dq->GetNEqu() >= 5
        && unsf.gama->GetNEqu() >= 1;
#endif
}

// In-place comparison of the device q planes against a rerun of the unchanged
// host walk on the same inputs (ONEFLOW_UPDATE_SELFCHECK=1).  The host result
// stays the consumed one, mirroring the sweep and viscous selfchecks.  Both
// absolute and relative worst cases are reported; `differing` counts every
// cell/equation pair whose bit patterns differ beyond a 1e-12 relative gap.
void ReportFlowFieldUpdateSelfCheck(
    const std::vector< RealField > & deviceQ,
    const MRField * hostQ,
    int nCells )
{
    long differing = 0;
    Real worstAbs = 0.0;
    Real worstRel = 0.0;
    int worstCell = -1;
    int worstEquation = -1;
    for ( int equation = 0; equation < 5; ++ equation )
    {
        const auto & host = ( * hostQ )[ equation ];
        for ( int cId = 0; cId < nCells; ++ cId )
        {
            const Real device = deviceQ[ equation ][ cId ];
            const Real hostValue = host[ cId ];
            if ( device == hostValue ) continue;
            const Real absDiff = std::fabs( device - hostValue );
            const Real scale =
                std::max( std::fabs( device ), std::fabs( hostValue ) );
            const Real relative = scale > 0.0 ? absDiff / scale : 0.0;
            if ( relative > 1.0e-12 ) ++ differing;
            if ( relative > worstRel )
            {
                worstRel = relative;
                worstAbs = absDiff;
                worstCell = cId;
                worstEquation = equation;
            }
        }
    }
    std::cout << std::setprecision( 17 );
    std::cout << "UPDATE_SELFCHECK"
              << " step=" << Iteration::outerSteps
              << " rank=" << Parallel::GetPid()
              << " zid=" << ZoneState::zid
              << " cells=" << nCells
              << " differing=" << differing
              << " worst_abs=" << worstAbs
              << " worst_rel=" << worstRel
              << " at_cell=" << worstCell
              << " at_eq=" << worstEquation
              << std::endl;
}

}

void UNsUpdate::UpdateFlowField( int solverType )
{
    if ( UseHipDeviceStateUpdate( solverType ) )
    {
#ifdef ONEFLOW_ENABLE_HIP
        UnsGrid * grid = Zone::GetUnsGrid();
        ug.Init();
        unsf.Init();

        CellStateUpdateView view;
        view.nCells = ug.nCells;
        view.nGhostCells = ug.nTCell - ug.nCells;
        view.nEquations = nscom.nEqu;
        view.timeStep = ( * unsf.timestep )[ 0 ].data();
        view.cellVolume = ug.cvol->data();
        view.gamma = nscom.gama_ref;
        view.rkCoefficient = 1.0;
        view.cacheKey = grid;
        view.retainResidentState = RetainHipStateForBoundary();
        const bool deviceAuthoritative =
            view.retainResidentState && UseDeviceAuthoritativeHipState();
        view.deviceAuthoritative = deviceAuthoritative;
        for ( int equation = 0; equation < view.nEquations; ++ equation )
        {
            view.primitive[ equation ] = ( * unsf.q )[ equation ].data();
        }
        // With a device-authoritative state the primitive field stays on the
        // device and the host mirror is refreshed on demand; the 5-equation
        // download per stage was the single largest fixed cost.
        HipFluxBackend::Shared().UpdatePrimitiveState(
            view, ! deviceAuthoritative );
        if ( ! deviceAuthoritative )
        {
            for ( int cId = 0; cId < ug.nCells; ++ cId )
            {
                const Real density = ( * unsf.q )[ IDX::IR ][ cId ];
                const Real pressure = ( * unsf.q )[ IDX::IP ][ cId ];
                ( * unsf.tempr )[ 0 ][ cId ] =
                    pressure / ( nscom.statecoef * density );
            }
        }
        this->DumpUpdatedStateTrace();
        return;
#endif
    }

    GetUpdateField( solverType, this->q, this->dq );

    ug.Init();
    unsf.Init();

#ifdef ONEFLOW_ENABLE_HIP
    // B.5: the LU-SGS update on the device (explicit opt-in, LU-SGS task
    // only).  On success the host q planes already hold the consumed result
    // (the host rerun's, in selfcheck mode), so only the state trace remains.
    if ( TaskState::task != nullptr
         && TaskState::task->taskName == kUpdateFlowFieldLusgsTaskName
         && this->UpdateFlowFieldHip() )
    {
        this->DumpUpdatedStateTrace();
        return;
    }
#endif

#ifdef ONEFLOW_ENABLE_HIP
    // This is the host fallback (UseHipDeviceStateUpdate returned false, e.g.
    // the viscous flagship).  With a device-authoritative resident state the
    // host mirror is stale by design, so refresh it BEFORE the per-cell update
    // reads unsf.q via PrepareData().  Doing this after the loop instead
    // overwrites the freshly computed host q with the old device state and the
    // solution freezes from the next step on (8-zone flagship, res.dat step 3+).
    if ( HipProductionBackendSelected() )
        NsRefreshHostStateMirror();
#endif

    // Optional CPU-vs-HIP numerical trace at the host state-update entry (off
    // by default).  It now follows the step up to ONEFLOW_TRACE_MAX_STEPS
    // instead of stopping at step 2, so the onset step is covered.  The
    // pre-loop line reads q right after the mirror refresh and dq as LU-SGS
    // left it; the per-field non-finite census is on the line.
    const bool updateTrace = UpdateTraceRequested();
    if ( updateTrace )
    {
        DumpUpdateTraceLine( "TRACE_UPD", true );
        DumpFirstSickCell( "TRACE_UPD_SICK" );
        NsTraceZeroGhostCensus( "UPDATE_PRE" );
    }

    this->HostFlowFieldUpdateLoop();

    // Post-loop twin of the trace above: q now holds q0 + dq.  A non-finite
    // here on top of a finite dq above means the update arithmetic itself
    // produced it; a clean q here followed by NaN at the next TRACE_UPD points
    // at the device round trip in between.
    // The checksum line reduces the same owned cells in the same order in
    // both arms, so it is the bit-level state comparator for the residual
    // deviation that survives the NaN fix.
    if ( updateTrace )
    {
        DumpUpdateTraceLine( "TRACE_UPD_POST", false );
        DumpQChecksum( "TRACE_QSUM" );
        DumpFirstSickCell( "TRACE_UPD_POST_SICK" );
        NsTraceZeroGhostCensus( "UPDATE_POST" );
    }

    // The host update rewrote owned cells of the host q mirror.  Publish that
    // mutation so the next device consumer re-uploads instead of reusing the
    // stale resident state.  Do NOT call NsRefreshHostStateMirror() here: it
    // copies device -> host and would undo the update just computed above.
    // The mirror was refreshed before the loop, which is the correct order.
#ifdef ONEFLOW_ENABLE_HIP
    if ( HipProductionBackendSelected() )
    {
        HipFluxBackend::Shared().NotifyHostFieldStateModified(
            Zone::GetUnsGrid() );
    }
#endif

    this->DumpUpdatedStateTrace();
}

void UNsUpdate::HostFlowFieldUpdateLoop()
{
    for ( int cId = 0; cId < ug.nCells; ++ cId )
    {
        ug.cId = cId;

        this->PrepareData();

        this->CalcFlowField();

        this->UpdateFlowFieldValue();
    }
}

bool UNsUpdate::UpdateFlowFieldHip()
{
#ifdef ONEFLOW_ENABLE_HIP
    if ( ! HipFlowFieldUpdateRequested() ) return false;
    // The trace hooks read the per-cell host walk; keep them on the host path.
    if ( UpdateTraceRequested() ) return false;
    if ( ! HipFlowFieldUpdateSupported() ) return false;

    // Same ordering as the host fallback: if the device owned a newer q the
    // mirror would be refreshed before unsf.q is read (a no-op in the
    // LU-SGS chain, where the sweeps stage from the host mirror).
    NsRefreshHostStateMirror();

    UnsGrid * grid = Zone::GetUnsGrid();
    NsFlowFieldUpdateView view;
    view.nCells = ug.nCells;
    view.nGhostCells = ug.nTCell - ug.nCells;
    view.nEquations = nscom.nEqu;
    view.gamma = ( * unsf.gama )[ 0 ].data();
    view.cacheKey = grid;
    for ( int equation = 0; equation < 5; ++ equation )
    {
        view.q[ equation ] = ( * unsf.q )[ equation ].data();
        view.dq[ equation ] = ( * unsf.dq )[ equation ].data();
    }

    // In-place selfcheck (ONEFLOW_UPDATE_SELFCHECK=1): snapshot q, run the
    // device update, then restore q and rerun the unchanged host walk on the
    // same inputs.  The host result stays the consumed one.
    const char * selfCheckEnv = std::getenv( "ONEFLOW_UPDATE_SELFCHECK" );
    const bool selfCheck = selfCheckEnv != nullptr && selfCheckEnv[ 0 ] != '0';
    std::vector< RealField > preQ;
    if ( selfCheck )
    {
        preQ.resize( 5 );
        for ( int equation = 0; equation < 5; ++ equation )
        {
            preQ[ equation ] = ( * unsf.q )[ equation ];
        }
    }

    if ( ! HipFluxBackend::Shared().UpdateFlowFieldFromDq( view ) )
    {
        // A cell tripped the non-physical guard: the host state is untouched,
        // so the host walk owns the probe report, the fix and the
        // ONEFLOW_FAIL_ON_NONPHYSICAL abort with unchanged semantics.
        return false;
    }

    std::vector< RealField > deviceQ;
    if ( selfCheck )
    {
        deviceQ.resize( 5 );
        for ( int equation = 0; equation < 5; ++ equation )
        {
            deviceQ[ equation ] = ( * unsf.q )[ equation ];
            ( * unsf.q )[ equation ] = preQ[ equation ];
        }
    }

    // The host q mirror changed (device result downloaded, or the host rerun
    // below); publish so the next device consumer re-uploads instead of
    // reusing the stale resident state.
    HipFluxBackend::Shared().NotifyHostFieldStateModified( grid );

    if ( selfCheck )
    {
        this->HostFlowFieldUpdateLoop();
        ReportFlowFieldUpdateSelfCheck( deviceQ, unsf.q, ug.nCells );
    }
    return true;
#else
    return false;
#endif
}

void UNsUpdate::DumpUpdatedStateTrace()
{
    const char * configured = std::getenv( "ONEFLOW_UNS_STAGE_TRACE_FILE" );
    if ( configured == nullptr || configured[ 0 ] == 0 ) return;
#ifdef ONEFLOW_ENABLE_HIP
    // The trace reads the host mirror; pull the complete field back first when
    // the device owns it.
    NsRefreshHostStateMirror();
#endif
    const std::string tracePath = RankAwareTracePath( configured );
    if ( unsf.q == nullptr )
    {
        throw std::runtime_error(
            "UNs state trace requested before flow state is available" );
    }

    static std::uint32_t sequence = 0;
    AppendStateStageTrace(
        tracePath.c_str(), sequence,
        static_cast< std::uint64_t >( ug.nCells ),
        static_cast< std::uint32_t >( nscom.nTEqu ), * unsf.q );
    ++ sequence;
}

void UNsUpdate::PrepareData()
{
    for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
    {
        nscom.prim [ iEqu ] = ( * unsf.q )[ iEqu ][ ug.cId ];
        nscom.prim0[ iEqu ] = ( * unsf.q )[ iEqu ][ ug.cId ];
    }

    for ( int iEqu = 0; iEqu < nscom.nTModel; ++ iEqu )
    {
        nscom.t [ iEqu ] = ( * unsf.tempr )[ iEqu ][ ug.cId ];
        nscom.t0[ iEqu ] = ( * unsf.tempr )[ iEqu ][ ug.cId ];
    }

    for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
    {
        nscom.dq[ iEqu ] = ( * unsf.dq )[ iEqu ][ ug.cId ];
    }

    nscom.gama = ( * unsf.gama )[ 0 ][ ug.cId ];
}

void UNsUpdate::DumpProbeInfo()
{
    const Real density  = nscom.prim[ IDX::IR ];
    const Real pressure = nscom.prim[ IDX::IP ];

    // Name the offending field(s).  The caller's `<= 0` guard is blind to NaN
    // (every comparison with NaN is false), so a non-finite state is reported
    // only from the trace path; say which field it is and of which kind.
    std::string bad;
    auto note = [&]( const char * field, Real value )
    {
        const bool nonFinite = ! std::isfinite( value );
        if ( ! nonFinite && ! ( value <= 0.0 ) ) return;
        if ( ! bad.empty() ) bad += ',';
        bad += field;
        bad += nonFinite ? ":nonfinite" : ":nonpositive";
    };
    note( "density", density );
    note( "pressure", pressure );

    std::cout << std::setprecision( 17 );
    std::cout << "Warning : non-physical state"
              << " step = " << Iteration::outerSteps
              << ", inner = " << Iteration::innerSteps
              << ", rank = " << Parallel::GetPid()
              << ", zid = " << ZoneState::zid
              << ", cid = " << ug.cId
              << ", bad = " << ( bad.empty() ? "none" : bad )
              << ", density = " << density
              << ", pressure = " << pressure
              << ", density_bits = 0x" << std::hex << ValueBits( density ) << std::dec
              << ", pressure_bits = 0x" << std::hex << ValueBits( pressure ) << std::dec;
    for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
    {
        std::cout << ", prim0[" << iEqu << "] = " << nscom.prim0[ iEqu ];
    }
    for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
    {
        std::cout << ", dq[" << iEqu << "] = " << nscom.dq[ iEqu ];
    }
    std::cout << ", gama = " << nscom.gama
              << ", timestep = " << nscom.timestep
              << ", dt = " << nscom.dt;
    if ( unsf.timestep != nullptr && ug.cId < FieldExtent( unsf.timestep ) )
    {
        std::cout << ", timestep_field = " << ( * unsf.timestep )[ 0 ][ ug.cId ];
    }
    std::cout << std::endl;
}

void UNsUpdate::SolutionFix()
{
    nscom.prim = 0;

    Real sumV = 0.0;

    int fn = ( * ug.c2f )[ ug.cId ].size();

    for ( int iFace = 0; iFace < fn; ++ iFace )
    {
        int fId = ( * ug.c2f )[ ug.cId ][ iFace ];

        ug.lc = ( * ug.lcf )[ fId ];
        ug.rc = ( * ug.rcf )[ fId ];

        int iNei = ug.lc;
        if ( ug.cId == ug.lc  ) iNei = ug.rc;

        Real volN = one;

        sumV += volN;

        for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
        {
            Real f = ( * unsf.q )[ iEqu ][ iNei ];
            if ( iEqu == IDX::IR || iEqu == IDX::IP )
            {
                f = ABS( f );
            }
            nscom.prim[ iEqu ] += f * volN;
        }
    }

    Real rVol = 1.0 / sumV;

    for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
    {
        nscom.prim[ iEqu ] *= rVol;
    }
}

void UNsUpdate::UpdateFlowFieldValue()
{
    for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
    {
        ( * unsf.q )[ iEqu ][ ug.cId ] = nscom.prim[ iEqu ];
    }

    for ( int iEqu = 0; iEqu < nscom.nTModel; ++ iEqu )
    {
        ( * unsf.tempr )[ iEqu ][ ug.cId ] = nscom.t[ iEqu ];
    }
}

EndNameSpace
