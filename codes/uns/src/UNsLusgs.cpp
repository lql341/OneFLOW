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

#include "UNsLusgs.h"
#include "NsLusgsPolicy.h"
#include "NsInvFluxPolicy.h"
#include "TimeStepPolicy.h"
#include "UNsSpectrum.h"
#include "UCom.h"
#include "UNsCom.h"
#include "Com.h"
#include "UnsGrid.h"
#include "CellMesh.h"
#include "CellTopo.h"
#include "Zone.h"
#include "NsCtrl.h"
#include "NsIdx.h"
#include "HXMath.h"
#include "NsRhs.h"
#include "Parallel.h"
#include "Iteration.h"
#include "ZoneState.h"
#include "DataBase.h"
#include "FieldWrap.h"
#include "SolverDef.h"
#include "SweepLevelSchedule.h"
#include "ZoneState.h"
#include "HipProductionPolicy.h"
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
#include <set>


BeginNameSpace( ONEFLOW )

namespace
{

// ---- ONEFLOW_TRACE_POINTS diagnostics of the host LU-SGS sweeps -----------
// Off by default; read-only.  The B.4.1 L4 census (UNsUpdate.cpp) found dq
// non-finite for every owned cell at step 2 while q, res, gradients,
// viscosities and all spectral radii were finite, with the DCU default NaN
// payload.  That leaves two candidates: the sweep computes the NaN from a
// face-level input the census did not cover, or dq is overwritten after the
// sweep.  These hooks time-stamp dq through one implicit step to decide which.

bool LusgsTraceOn()
{
    // Env and limit are cached; the step is evaluated on every call.
    static const int limit = []
    {
        if ( std::getenv( "ONEFLOW_TRACE_POINTS" ) == nullptr ) return -1;
        const char * value = std::getenv( "ONEFLOW_TRACE_MAX_STEPS" );
        return ( value != nullptr && value[ 0 ] != '\0' )
            ? std::atoi( value ) : 16;
    }();
    return limit >= 0 && Iteration::outerSteps <= limit;
}

std::uint64_t Bits( Real value )
{
    std::uint64_t bits = 0;
    std::memcpy( &bits, &value, sizeof( value ) );
    return bits;
}

struct NonFiniteCount
{
    int count = 0;
    int equation = -1;
    int cell = -1;
    Real value = 0.0;
};

NonFiniteCount CountNonFinite( const MRField * field )
{
    NonFiniteCount result;
    if ( field == nullptr ) return result;
    for ( int eq = 0; eq < static_cast< int >( field->GetNEqu() ); ++ eq )
    {
        const auto & values = ( * field )[ eq ];
        for ( int c = 0; c < static_cast< int >( values.size() ); ++ c )
        {
            if ( std::isfinite( values[ c ] ) ) continue;
            if ( result.count == 0 )
            {
                result.equation = eq;
                result.cell = c;
                result.value = values[ c ];
            }
            ++result.count;
        }
    }
    return result;
}

void PrintCount( const char * name, const NonFiniteCount & count, int nCells )
{
    std::cout << " nf_" << name << "=" << count.count;
    if ( count.count == 0 ) return;
    std::cout << "(first eq" << count.equation << " cell " << count.cell
              << ( count.cell >= nCells ? " ghost" : " owned" )
              << " = " << count.value
              << " bits=0x" << std::hex << Bits( count.value ) << std::dec
              << ")";
}

// dq census at a fixed point of the implicit step; the gradient census rides
// along because the sweep's viscous term reads the host gradient of the
// neighbour cell.
void DumpLusgsCensus( const char * tag )
{
    if ( ! LusgsTraceOn() ) return;
    const int nCells = ug.nCells;
    std::cout << std::setprecision( 17 );
    std::cout << "TRACE_LUSGS " << tag << " step=" << Iteration::outerSteps
              << " rank=" << Parallel::GetPid()
              << " zid=" << ZoneState::zid;
    PrintCount( "dq", CountNonFinite( unsf.dq ), nCells );
    PrintCount( "res", CountNonFinite(
        FieldHome::GetResidualField( Zone::GetUnsGrid(), NS_SOLVER ) ), nCells );
    PrintCount( "impsr", CountNonFinite( unsf.impsr ), nCells );
    PrintCount( "dqdx", CountNonFinite( GetFieldPointer< MRField >(
        Zone::GetUnsGrid(), "dqdx" ) ), nCells );
    std::cout << std::endl;
}

// Called right after a cell's dq has been written: the first cell (in sweep
// order) whose fresh value is non-finite gets its full input row.  A row
// here means the sweep itself produced the NaN; no row plus a non-finite
// census after the sweep means dq was overwritten afterwards.
void ReportWriteTimeNonFinite()
{
    if ( ! LusgsTraceOn() ) return;
    bool bad = false;
    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
    {
        if ( ! std::isfinite( ( * unsf.dq )[ iEqu ][ ug.cId ] ) ) bad = true;
    }
    if ( ! bad ) return;
    static std::map< int, int > reported;   // zone -> step
    int & last = reported[ ZoneState::zid ];
    if ( last == Iteration::outerSteps ) return;
    last = Iteration::outerSteps;

    std::cout << std::setprecision( 17 );
    std::cout << "TRACE_LUSGS_WRITENAN step=" << Iteration::outerSteps
              << " rank=" << Parallel::GetPid()
              << " zid=" << ZoneState::zid
              << " cell=" << ug.cId;
    std::cout << " dq[";
    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
        std::cout << ( iEqu ? "," : "" ) << ( * unsf.dq )[ iEqu ][ ug.cId ];
    std::cout << "] rhs[";
    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
        std::cout << ( iEqu ? "," : "" ) << nslu.rhs[ iEqu ];
    std::cout << "] impsr=" << nslu.radius[ 0 ]
              << " q0=" << ( * unsf.q )[ IDX::IR ][ ug.cId ]
              << " p0=" << ( * unsf.q )[ IDX::IP ][ ug.cId ]
              << " gama=" << ( * unsf.gama )[ 0 ][ ug.cId ];
    // Face neighbours of this cell: the ladder the sweep climbs.
    const int fn = static_cast< int >( ( * ug.c2f )[ ug.cId ].size() );
    for ( int iFace = 0; iFace < fn; ++ iFace )
    {
        const int fId = ( * ug.c2f )[ ug.cId ][ iFace ];
        const int lc = ( * ug.lcf )[ fId ];
        const int rc = ( * ug.rcf )[ fId ];
        const int nei = ( lc == ug.cId ) ? rc : lc;
        std::cout << " nei=" << nei << ( nei >= ug.nCells ? "(ghost)[" : "[" );
        for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
        {
            const Real v = ( * unsf.dq )[ iEqu ][ nei ];
            std::cout << ( iEqu ? "," : "" ) << v;
            if ( ! std::isfinite( v ) )
                std::cout << "/0x" << std::hex << Bits( v ) << std::dec;
        }
        std::cout << "]";
    }
    std::cout << std::endl;
}

// Called after one face's increment has been added: the first face (per step
// and zone) whose accumulated rhs0 turns non-finite gets its complete input
// row -- mesh geometry at the neighbour, the neighbour's state and q, the Roe
// face state, the split eigenvalues, both increments -- so the NaN-carrying
// quantity is read off directly instead of inferred.  The cell-level row
// above already shows that every host *field* is finite; only these
// per-face/scratch/geometric quantities remain as candidates.
void ReportFaceNonFinite()
{
    if ( ! LusgsTraceOn() ) return;
    bool bad = false;
    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
    {
        if ( ! std::isfinite( nslu.rhs0[ iEqu ] ) ) bad = true;
    }
    if ( ! bad ) return;
    static std::map< int, int > reported;   // zone -> step
    int & last = reported[ ZoneState::zid ];
    if ( last == Iteration::outerSteps ) return;
    last = Iteration::outerSteps;

    auto value = []( Real v )
    {
        std::cout << v;
        if ( ! std::isfinite( v ) )
            std::cout << "/0x" << std::hex << Bits( v ) << std::dec;
    };
    auto row = [&]( const char * name, const RealField & f )
    {
        std::cout << " " << name << "[";
        for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
        {
            if ( iEqu ) std::cout << ',';
            value( f[ iEqu ] );
        }
        std::cout << "]";
    };

    const int rc = ug.rc;
    std::cout << std::setprecision( 17 );
    std::cout << "TRACE_LUSGS_FACENAN step=" << Iteration::outerSteps
              << " rank=" << Parallel::GetPid()
              << " zid=" << ZoneState::zid
              << " cell=" << ug.cId << " face=" << ug.fId
              << " lc=" << ug.lc << " rc=" << rc
              << ( rc >= ug.nCells ? "(ghost)" : "(owned)" )
              << " swap=" << gcom.swapflag
              << " visSRModel=" << nscom.visSRModel
              << " xfn="; value( gcom.xfn );
    std::cout << " yfn="; value( gcom.yfn );
    std::cout << " zfn="; value( gcom.zfn );
    std::cout << " vfn="; value( gcom.vfn );
    std::cout << " farea="; value( gcom.farea );
    std::cout << " xcc1="; value( gcom.xcc1 );
    std::cout << " xcc2="; value( gcom.xcc2 );
    std::cout << " ycc2="; value( gcom.ycc2 );
    std::cout << " zcc2="; value( gcom.zcc2 );
    std::cout << " cvol_rc="; value( ( * ug.cvol )[ rc ] );
    std::cout << " lc_vol="; value( ( * ug.cvol )[ ug.lc ] );
    std::cout << " visl_rc="; value( ( * unsf.visl )[ 0 ][ rc ] );
    std::cout << " vist_rc="; value( ( * unsf.vist )[ 0 ][ rc ] );
    std::cout << " gama_rc="; value( ( * unsf.gama )[ 0 ][ rc ] );
    std::cout << " nscom_gama="; value( nscom.gama );
    std::cout << " nslu_gama="; value( nslu.gama );
    std::cout << " nscom_visl="; value( nscom.visl );
    std::cout << " nscom_vist="; value( nscom.vist );
    std::cout << " reynolds="; value( nscom.reynolds );
    std::cout << " q1[IR]="; value( nscom.q1[ IDX::IR ] );
    std::cout << " q2[IR]="; value( nscom.q2[ IDX::IR ] );
    row( "primj", nslu.primj );
    row( "dqj", nslu.dqj );
    row( "primF", nslu.primF );
    std::cout << " lmd=("; value( nslu.lmdOnFace1 );
    std::cout << ','; value( nslu.lmdOnFace2 );
    std::cout << ','; value( nslu.lmdOnFace3 );
    std::cout << ") vissr="; value( nscom.vissr );
    std::cout << " visrad="; value( nslu.visrad );
    row( "dfj", nslu.dfj );
    row( "rhs0", nslu.rhs0 );
    std::cout << std::endl;
}

// B.5.1 design datum: the dependency-level census of this zone's Gauss-Seidel
// sweep graph.  The NS LU-SGS lower/upper walks depend on smaller/larger cell
// ids through the same faces the shared schedule utilities model, so the level
// count printed here is the per-sweep kernel-launch budget a device port pays
// (levels run in order on one stream; cells inside a level are independent).
// Read-only, off unless ONEFLOW_TRACE_POINTS is set, once per grid per rank.
void DumpSweepLevelCensus()
{
    if ( std::getenv( "ONEFLOW_TRACE_POINTS" ) == nullptr ) return;
    UnsGrid * grid = Zone::GetUnsGrid();
    if ( grid == nullptr ) return;
    static std::set< const void * > reported;
    if ( reported.count( grid ) != 0 ) return;
    reported.insert( grid );

    ug.Init();
    const int nCells = ug.nCells;
    const int nFaces = ug.nFaces;
    if ( nCells <= 0 || nFaces <= 0 ) return;
    const int * leftCell = ug.lcf->data();
    const int * rightCell = ug.rcf->data();

    std::vector< int > offsets;
    std::vector< int > ids;
    BuildCellFaceCsr(
        leftCell, rightCell, nCells, nFaces, ug.nBFaces, offsets, ids );

    std::vector< int > levelOffset[ 2 ];
    std::vector< int > levelCells[ 2 ];
    for ( int direction = 0; direction < 2; ++ direction )
    {
        ComputeSweepLevels(
            offsets, ids, leftCell, rightCell, nCells, ug.nBFaces,
            direction == 0, levelOffset[ direction ],
            levelCells[ direction ] );
        const std::vector< int > & offset = levelOffset[ direction ];
        const int levels = static_cast< int >( offset.size() ) - 1;
        if ( levels <= 0 ) continue;

        std::vector< int > sizes( levels );
        int smallest = nCells;
        int largest = 0;
        for ( int level = 0; level < levels; ++ level )
        {
            const int size = offset[ level + 1 ] - offset[ level ];
            sizes[ level ] = size;
            smallest = std::min( smallest, size );
            largest = std::max( largest, size );
        }
        std::nth_element(
            sizes.begin(), sizes.begin() + levels / 2, sizes.end() );
        std::cout << "TRACE_LUSGS_LEVELS"
                  << " direction=" << ( direction == 0 ? "lower" : "upper" )
                  << " step=" << Iteration::outerSteps
                  << " rank=" << Parallel::GetPid()
                  << " zid=" << ZoneState::zid
                  << " nCells=" << nCells
                  << " nLevels=" << levels
                  << " level_min=" << smallest
                  << " level_median=" << sizes[ levels / 2 ]
                  << " level_max=" << largest
                  << std::endl;
    }
}

// Per-grid sweep schedule for the NS device LU-SGS path: the cell-face CSR
// plus one level list per direction, rebuilt only when the grid's face arrays
// change identity.  Same shape as the SA schedule in UTurbLusgs.cpp.
struct NsLusgsSweepSchedule
{
    std::vector< int > offsets;
    std::vector< int > ids;
    std::vector< int > levelOffset[ 2 ];
    std::vector< int > levelCells[ 2 ];
    const int * cachedLeft = nullptr;
    const int * cachedRight = nullptr;
    int cachedCells = -1;
    int cachedFaces = -1;
    bool valid = false;
};

NsLusgsSweepSchedule & NsLusgsSchedule()
{
    static NsLusgsSweepSchedule schedule;
    return schedule;
}

// In-place comparison of the device sweep's dq against the host walk's dq on
// identical inputs (the selfcheck restores dq and reruns the host sweep after
// the device one).  Both absolute and relative worst cases are reported: a
// near-zero delta can fail a relative tolerance while its absolute difference
// is negligible - the viscous selfcheck records that lesson.
void ReportLusgsSelfCheck(
    bool lowerSweep,
    const std::vector< RealField > & deviceDq,
    const MRField * hostDq,
    int nCells )
{
    long differing = 0;
    Real worstAbs = 0.0;
    Real worstRel = 0.0;
    int worstCell = -1;
    int worstEquation = -1;
    for ( int equation = 0; equation < 5; ++ equation )
    {
        const auto & host = ( * hostDq )[ equation ];
        for ( int cId = 0; cId < nCells; ++ cId )
        {
            const Real device = deviceDq[ equation ][ cId ];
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
    std::cout << "LUSGS_SELFCHECK sweep=" << ( lowerSweep ? "lower" : "upper" )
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

UNsLusgs::UNsLusgs()
{
}

UNsLusgs::~UNsLusgs()
{
}

void UNsLusgs::SingleSweep()
{
    this->LowerSweep();
    this->UpperSweep();
}

void UNsLusgs::Init()
{
    UnsGrid * grid = Zone::GetUnsGrid();
    FaceTopo & faceTopo = grid->GetFaceTopo();
    CellTopo & cellTopo = grid->GetCellMesh().GetCellTopo();
    cellTopo.CalcC2f( faceTopo );
    ug.Init();
    nslu.Init();
    unsf.Init();
    DumpSweepLevelCensus();
    this->CalcSpectrum();
}

void UNsLusgs::CalcSpectrum()
{
    UNsSpectrum unsSpectrum;
    unsSpectrum.CalcImplicitSpectrum();
}

void UNsLusgs::LowerSweep()
{
    if ( this->SweepHip( true ) ) return;
    this->HostLowerSweep();
}

void UNsLusgs::HostLowerSweep()
{
    this->Init();
    DumpLusgsCensus( "LOWER_INIT" );
    NsTraceZeroGhostCensus( "LUSGS_LOWER_INIT" );

    for ( int cId = 0; cId < ug.nCells; ++ cId )
    {
        ug.cId = cId;
        gcom.blank = ( * ug.blankf )[ ug.cId ];

        if ( this->IsOversetCell() )
        {
            this->ZeroOversetCell();
        }
        else
        {
            this->PrepareSweep();

            this->ZeroFluxIncrement();
        
            this->SolveLowerCell();

            this->CalcLowerChange();
        }

        this->Update();
    }
    DumpLusgsCensus( "LOWER_END" );

    //UploadInterfaceValue( grid, dqField, "dqField",  numberOfTotalEquations );
}

void UNsLusgs::UpperSweep()
{
    if ( this->SweepHip( false ) ) return;
    this->HostUpperSweep();
}

void UNsLusgs::HostUpperSweep()
{
    this->Init();
    DumpLusgsCensus( "UPPER_INIT" );
    //this->LusgsBoundary();
    //DownloadInterfaceValue( grid, dqField, "dqField",  numberOfTotalEquations );
    
    for ( int cId = ug.nCells - 1; cId >= 0; -- cId )
    {
        ug.cId = cId;
        gcom.blank = ( * ug.blankf )[ ug.cId ];

        if ( this->IsOversetCell() )
        {
            this->ZeroOversetCell();
        }
        else
        {
            this->PrepareSweep();

            this->ZeroFluxIncrement();

            this->SolveUpperCell();

            this->CalcUpperChange();
        }

        this->Update();
    }
    DumpLusgsCensus( "UPPER_END" );
}

bool UNsLusgs::SweepHip( bool lowerSweep )
{
#ifdef ONEFLOW_ENABLE_HIP
    // Explicit opt-in: the feature is NOT in the HipProductionPolicy
    // whitelist until the sweep selfcheck and the gate ladder pass, so
    // unset still means the unchanged host walk.
    if ( ! HipProductionFeatureEnabled( "ONEFLOW_ENABLE_UNS_HIP_LUSGS" ) )
    {
        return false;
    }
    // Five-equation mean flow only: the extra-equation branches of the host
    // walk (nBEqu < nEqu) have no transcription in the kernel.
    if ( nscom.nEqu != 5 ) return false;
    // The multi-sweep branches carry a drhs accumulation the kernel does not
    // reproduce.  Note the > 1 comparison: nslu.numberOfSweeps is never
    // assigned anywhere, so its runtime value is 0 and must stay a valid
    // single sweep (the SA path's "!= 1" guard is the landmine that keeps its
    // device sweep dead).
    if ( nslu.numberOfSweeps > 1 ) return false;
    if ( ns_ctrl.lusgsFacePressureMode != 0
         && ns_ctrl.lusgsFacePressureMode != 1 )
    {
        return false;
    }

    UnsGrid * grid = Zone::GetUnsGrid();
    if ( grid == nullptr ) return false;
    if ( unsf.q == nullptr || unsf.dq == nullptr || unsf.rhs == nullptr
         || unsf.impsr == nullptr || unsf.gama == nullptr
         || unsf.visl == nullptr || unsf.vist == nullptr
         || ug.lcf == nullptr || ug.rcf == nullptr || ug.xfn == nullptr
         || ug.yfn == nullptr || ug.zfn == nullptr || ug.vfn == nullptr
         || ug.farea == nullptr || ug.xcc == nullptr || ug.ycc == nullptr
         || ug.zcc == nullptr || ug.cvol == nullptr || ug.blankf == nullptr )
    {
        return false;
    }

    // Same entry work as the host walk: field pointers, the level census and
    // the implicit spectrum (idempotent; the INIT_LUSGS task already ran it).
    this->Init();
    if ( nslu.nBEqu != nslu.nEqu ) return false;

    const int nCells = ug.nCells;
    const int nFaces = ug.nFaces;
    if ( nCells <= 0 || nFaces <= 0 ) return false;
    const int * leftCell = ug.lcf->data();
    const int * rightCell = ug.rcf->data();

    NsLusgsSweepSchedule & schedule = NsLusgsSchedule();
    if ( ! schedule.valid
         || schedule.cachedLeft != leftCell
         || schedule.cachedRight != rightCell
         || schedule.cachedCells != nCells
         || schedule.cachedFaces != nFaces )
    {
        BuildCellFaceCsr(
            leftCell, rightCell, nCells, nFaces, ug.nBFaces,
            schedule.offsets, schedule.ids );
        ComputeSweepLevels(
            schedule.offsets, schedule.ids, leftCell, rightCell,
            nCells, ug.nBFaces, true,
            schedule.levelOffset[ 0 ], schedule.levelCells[ 0 ] );
        ComputeSweepLevels(
            schedule.offsets, schedule.ids, leftCell, rightCell,
            nCells, ug.nBFaces, false,
            schedule.levelOffset[ 1 ], schedule.levelCells[ 1 ] );
        schedule.cachedLeft = leftCell;
        schedule.cachedRight = rightCell;
        schedule.cachedCells = nCells;
        schedule.cachedFaces = nFaces;
        schedule.valid = true;
    }

    const int direction = lowerSweep ? 0 : 1;
    const std::vector< int > & useOffset = schedule.levelOffset[ direction ];
    const std::vector< int > & useCells = schedule.levelCells[ direction ];
    const int nLevels = static_cast< int >( useOffset.size() ) - 1;
    if ( nLevels <= 0 ) return false;

    NsLusgsSweepView view;
    view.nCells = nCells;
    view.nFaces = nFaces;
    view.nLevels = nLevels;
    view.nGhostCells = ug.nTCell - nCells;
    view.nEquations = nscom.nEqu;
    view.cellFaceOffsets = schedule.offsets.data();
    view.cellFaceIds = schedule.ids.data();
    view.leftCell = leftCell;
    view.rightCell = rightCell;
    view.levelOffset = useOffset.data();
    view.levelCells = useCells.data();
    for ( int equation = 0; equation < 5; ++ equation )
    {
        view.q[ equation ] = ( * unsf.q )[ equation ].data();
        view.dq[ equation ] = ( * unsf.dq )[ equation ].data();
        view.rhs[ equation ] = ( * unsf.rhs )[ equation ].data();
    }
    view.implicitSpectrum = ( * unsf.impsr )[ 0 ].data();
    view.gamma = ( * unsf.gama )[ 0 ].data();
    view.laminarViscosity = ( * unsf.visl )[ 0 ].data();
    view.turbulentViscosity = ( * unsf.vist )[ 0 ].data();
    view.xNormal = ug.xfn->data();
    view.yNormal = ug.yfn->data();
    view.zNormal = ug.zfn->data();
    view.gridVelocity = ug.vfn->data();
    view.faceArea = ug.farea->data();
    view.xCell = ug.xcc->data();
    view.yCell = ug.ycc->data();
    view.zCell = ug.zcc->data();
    view.cellVolume = ug.cvol->data();
    view.blank = ug.blankf->data();
    view.viscous = vis_model.vismodel != 0;
    view.viscousSpectrumModel = nscom.visSRModel;
    view.facePressureMode = ns_ctrl.lusgsFacePressureMode;
    view.gammaConstant = nscom.gama;
    view.reynolds = nscom.reynolds;
    view.inversePrandtlLaminar = nscom.oprl;
    view.inversePrandtlTurbulent = nscom.oprt;
    view.lowerSweep = lowerSweep;
    view.numberOfSweeps = nslu.numberOfSweeps;
    view.cacheKey = grid;

    // In-place selfcheck (ONEFLOW_LUSGS_SELFCHECK=1): snapshot dq, run the
    // device sweep, then restore dq and rerun the unchanged host walk on the
    // same inputs.  The host result stays the consumed one, mirroring the
    // viscous selfcheck contract.
    const char * selfCheck = std::getenv( "ONEFLOW_LUSGS_SELFCHECK" );
    const bool check = selfCheck != nullptr && selfCheck[ 0 ] != '0';
    std::vector< RealField > preDq;
    if ( check )
    {
        preDq.resize( 5 );
        for ( int equation = 0; equation < 5; ++ equation )
        {
            preDq[ equation ] = ( * unsf.dq )[ equation ];
        }
    }

    HipFluxBackend::Shared().CalcLusgsSweep( view );

    if ( check )
    {
        std::vector< RealField > deviceDq( 5 );
        for ( int equation = 0; equation < 5; ++ equation )
        {
            deviceDq[ equation ] = ( * unsf.dq )[ equation ];
            ( * unsf.dq )[ equation ] = preDq[ equation ];
        }
        if ( lowerSweep )
        {
            this->HostLowerSweep();
        }
        else
        {
            this->HostUpperSweep();
        }
        ReportLusgsSelfCheck( lowerSweep, deviceDq, unsf.dq, nCells );
    }
    return true;
#else
    ( void ) lowerSweep;
    return false;
#endif
}

void UNsLusgs::SolveLowerCell()
{
    int fn = ( * ug.c2f )[ ug.cId ].size();
    for ( int iFace = 0; iFace < fn; ++ iFace )
    {
        int fId = ( * ug.c2f )[ ug.cId ][ iFace ];
        this->SolveLower( fId );
    }
}

void UNsLusgs::SolveUpperCell()
{
    int fn = ( * ug.c2f )[ ug.cId ].size();
    for ( int iFace = 0; iFace < fn; ++ iFace )
    {
        int fId = ( * ug.c2f )[ ug.cId ][ iFace ];
        this->SolveUpper( fId );
    }
}

void UNsLusgs::SolveLower( int fId )
{
    if ( this->CanNotLowerSolve( fId ) ) return;

    this->Solve( fId, - 1 );
}

void UNsLusgs::SolveUpper( int fId )
{
    if ( this->CanNotUpperSolve( fId ) ) return;

    this->Solve( fId, - 1 );
}

bool UNsLusgs::CanNotLowerSolve( int fId )
{
    ug.fId = fId;

    ug.lc = ( * ug.lcf )[ ug.fId ];
    ug.rc = ( * ug.rcf )[ ug.fId ];

    // One of lc  and rc must be cell itself.
    // Now its neighboring cell belongs to lower triangular
    return ( ug.lc > ug.cId || ug.rc > ug.cId );
}

bool UNsLusgs::CanNotUpperSolve( int fId )
{
    ug.fId = fId;

    ug.lc = ( * ug.lcf )[ ug.fId ];
    ug.rc = ( * ug.rcf )[ ug.fId ];

    // One of lc  and rc must be cell itself.
    // Now its neighboring cell belongs to upper triangular
    return ( ug.lc < ug.cId || ug.rc < ug.cId );
}

void UNsLusgs::Solve( int fId, int signValue )
{
    ug.fId = fId;

    ug.lc = ( * ug.lcf )[ ug.fId ];
    ug.rc = ( * ug.rcf )[ ug.fId ];

    this->SetMeshGeometry();

    this->PrepareData();

    this->GetStandardFluxIncrement( signValue );

    this->CalcViscousTerm();

    this->AddFluxIncrement();

    ReportFaceNonFinite();
}

void UNsLusgs::SetMeshGeometry()
{
    gcom.SetGeometry();
}

void UNsLusgs::PrepareData()
{
    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
    {
        nslu.primj[ iEqu ] = ( * unsf.q )[ iEqu ][ ug.rc ]; //Qfield is the original variable!
    }

    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
    {
        nslu.dqj[ iEqu ] = ( * unsf.dq )[ iEqu ][ ug.rc ];
    }

    this->PrepareDataFacePrim();

    nslu.gama = ( * unsf.gama )[ 0 ][ ug.rc ];
    nscom.visl = ( * unsf.visl )[ 0 ][ ug.rc ];
    nscom.vist = ( * unsf.vist )[ 0 ][ ug.rc ];

    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
    {
        nscom.q1[ iEqu ] = ( * unsf.q )[ iEqu ][ ug.lc ];
        nscom.q2[ iEqu ] = ( * unsf.q )[ iEqu ][ ug.rc ];
    }
}

void UNsLusgs::PrepareDataFacePrim()
{
    Real rl = ( * unsf.q )[ IDX::IR ][ ug.lc ];
    Real ul = ( * unsf.q )[ IDX::IU ][ ug.lc ];
    Real vl = ( * unsf.q )[ IDX::IV ][ ug.lc ];
    Real wl = ( * unsf.q )[ IDX::IW ][ ug.lc ];
    Real pl = ( * unsf.q )[ IDX::IP ][ ug.lc ];

    Real rr = ( * unsf.q )[ IDX::IR ][ ug.rc ];
    Real ur = ( * unsf.q )[ IDX::IU ][ ug.rc ];
    Real vr = ( * unsf.q )[ IDX::IV ][ ug.rc ];
    Real wr = ( * unsf.q )[ IDX::IW ][ ug.rc ];
    Real pr = ( * unsf.q )[ IDX::IP ][ ug.rc ];

    Real gl = ( * unsf.gama )[ 0 ][ ug.lc ];
    Real gr = ( * unsf.gama )[ 0 ][ ug.rc ];

    const Real hint_l = IdealGasStaticEnthalpy( rl, pl, gl );
    const Real hint_r = IdealGasStaticEnthalpy( rr, pr, gr );
    const Real hl = TotalEnthalpy( hint_l, SQR( ul, vl, wl ) );
    const Real hr = TotalEnthalpy( hint_r, SQR( ur, vr, wr ) );

    Real rm, um, vm, wm, pm, hm, gm;
    RoeAverageState(
        rl, ul, vl, wl, pl, hl, gl,
        rr, ur, vr, wr, pr, hr, gr,
        rm, um, vm, wm, pm, hm, gm );

    // The default mode preserves the legacy enthalpy closure. Mode 1 keeps
    // the Roe-weighted static pressure calculated by RoeAverageState().
    pm = LusgsFacePressureFromMode(
        ns_ctrl.lusgsFacePressureMode, pm,
        rm, hm, SQR( um, vm, wm ), gl );

    if ( pm <= 0.0 ) std::cout << "pm = " << pm << std::endl;

    nslu.primF[ IDX::IR ] = rm;
    nslu.primF[ IDX::IU ] = um;
    nslu.primF[ IDX::IV ] = vm;
    nslu.primF[ IDX::IW ] = wm;
    nslu.primF[ IDX::IP ] = pm;

    for ( int iEqu = nslu.nBEqu; iEqu < nslu.nEqu; ++ iEqu )
    {
        nslu.primF[ iEqu ] = half * ( ( * unsf.q )[ iEqu ][ ug.lc ] + ( * unsf.q )[ iEqu ][ ug.rc ] );
    }
}

void UNsLusgs::CalcViscousTerm()
{
    if ( vis_model.vismodel == 0 ) return;

    const Real density = LusgsFaceArithmeticMean(
        nscom.q1[ IDX::IR ], nscom.q2[ IDX::IR ] );

    if ( nscom.visSRModel == 1 )
    {
        nscom.vissr = ViscousFaceSpectralRadiusModel1(
            density, nscom.visl, nscom.vist, nscom.oprl, nscom.oprt,
            nscom.gama, nscom.reynolds, gcom.farea );
        nslu.visrad = LusgsViscousRadiusPerVolume(
            nscom.vissr, ( * ug.cvol )[ ug.rc ] );
    }
    else
    {
        const Real dist = ABS(
            gcom.xfn * ( gcom.xcc2 - gcom.xcc1 )
            + gcom.yfn * ( gcom.ycc2 - gcom.ycc1 )
            + gcom.zfn * ( gcom.zcc2 - gcom.zcc1 ) );
        const Real viscosity = nscom.visl + nscom.vist;
        nscom.vissr = ViscousFaceSpectralRadiusModel2(
            density, viscosity, dist, nscom.reynolds, gcom.farea );
        nslu.visrad = nscom.vissr;
    }

    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
    {
        nslu.rhs0[ iEqu ] += LusgsViscousSpectrumContribution(
            nslu.visrad, nslu.dqj[ iEqu ] );
    }
}

void UNsLusgs::PrepareSweep()
{
    // Optional CPU-vs-HIP numerical trace: does the RHS (residual) feeding
    // LU-SGS already differ, or does LU-SGS itself diverge? (off by default)
    if ( std::getenv( "ONEFLOW_TRACE_POINTS" ) != nullptr
         && Iteration::outerSteps <= 2 )
    {
        static int lusgsPrintCount = 0;
        if ( lusgsPrintCount < 8 && ug.cId == 254656 )
        {
            ++lusgsPrintCount;
            std::cout << std::setprecision( 17 );
            std::cout << "TRACE_LUSGS step=" << Iteration::outerSteps
                      << " cId=" << ug.cId
                      << " sweeps=" << nslu.numberOfSweeps;
            for ( int iEqu = 0; iEqu < nslu.nEqu && iEqu < 5; ++iEqu )
            {
                std::cout << " rhs" << iEqu << "=" << ( *unsf.rhs )[ iEqu ][ ug.cId ];
                std::cout << " dq0" << iEqu << "=" << ( *unsf.dq )[ iEqu ][ ug.cId ];
            }
            std::cout << std::endl;
        }
    }
    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
    {
        gcom.blank = ( * ug.blankf )[ ug.cId ];

        nslu.dqi[ iEqu ] = ( * unsf.dq  )[ iEqu ][ ug.cId ]; //The initial value of dqfield is 0 (conserved or original variable)
        nslu.rhs[ iEqu ] = ( * unsf.rhs )[ iEqu ][ ug.cId ]; //It is better to have RHS in RHS
    }

    if ( nslu.numberOfSweeps > 1 )
    {
        for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
        {
            nslu.dqi0[ iEqu ] = nslu.dqi[ iEqu ];
            nslu.drhs[ iEqu ] = ( * unsf.drhs )[ iEqu ][ ug.cId ];

            nslu.dqi[ iEqu ] = ( * unsf.rhs )[ iEqu ][ ug.cId ] - nslu.drhs[ iEqu ];
            ( * unsf.dq )[ iEqu ][ ug.cId ] = nslu.dqi[ iEqu ];
            nslu.drhs[ iEqu ] = 0.0;
        }
    }

    for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
    {
        nslu.radius[ iEqu ] = ( * unsf.impsr )[ 0 ][ ug.cId ];
    }
}

void UNsLusgs::Update()
{
    if ( nslu.numberOfSweeps > 1 )
    {
        for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
        {
            ( * unsf.dq   )[ iEqu ][ ug.cId ]  = nslu.dqi[ iEqu ];
            ( * unsf.drhs )[ iEqu ][ ug.cId ]  = nslu.drhs[ iEqu ];
        }
    }
    else
    {
        for ( int iEqu = 0; iEqu < nslu.nEqu; ++ iEqu )
        {
            ( * unsf.dq   )[ iEqu ][ ug.cId ]  = nslu.dqi[ iEqu ];
        }
    }
    ReportWriteTimeNonFinite();
}

EndNameSpace
