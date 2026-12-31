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

#include "UTimeStep.h"
#include "NsVisFluxPolicy.h"
#include "NsCom.h"
#include "UNsCom.h"
#include "UCom.h"
#include "TurbCom.h"
#include "UTurbCom.h"
#include "NsCtrl.h"
#include "Zone.h"
#include "Grid.h"
#include "UnsGrid.h"
#include "FaceTopo.h"
#include "FaceMesh.h"
#include "CellMesh.h"
#include "HXMath.h"
#include "Fatal.h"
#include "DataBase.h"
#include "FieldWrap.h"
#include "ZoneSharedFields.h"
#include "SolverDef.h"
#include "FieldBase.h"
#include "Iteration.h"
#include "Ctrl.h"
#include "GridState.h"
#include "ZoneState.h"
#include "SolverState.h"
#include "TimeIntegral.h"
#include "AccelRuntime.h"
#include "HipProductionPolicy.h"
#include "SweepLevelSchedule.h"
#include "Parallel.h"
#ifdef ONEFLOW_ENABLE_HIP
#include "HipFluxBackend.h"
#endif
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <vector>
#include <cmath>


BeginNameSpace( ONEFLOW )

namespace
{

bool HipTimeStepRequested()
{
    return HipProductionFeatureEnabled( "ONEFLOW_ENABLE_UNS_HIP_TIME_STEP" );
}

bool EnvironmentEnabled( const char * name )
{
    const char * value = std::getenv( name );
    return value != nullptr && value[ 0 ] == '1';
}

bool HipTimeStepSupported()
{
#ifndef ONEFLOW_ENABLE_HIP
    return false;
#else
    AccelRuntime & runtime = AccelRuntime::Instance();
    return runtime.IsInitialized()
        && runtime.Backend().Kind() == AccelBackendKind::HIP
        && SolverState::solverType == NS_SOLVER
        // Multi-zone is supported: the spectral radius reads the resident q
        // ghost, which the resident-state contract keeps equal to the host
        // mirror, and the timestep stays device-resident for the following
        // residual scaling.
        && GridState::gridLevel == 0
        && GridState::nGrids == 1
        && nscom.nEqu == 5
        && nscom.chemModel == 0
        && nscom.nTModel == 1
        && vis_model.vismodel == 0
        && nscom.timestepModel == 0
        && ctrl.time_integral == MULTI_STAGE
        && ctrl.idualtime == 0
        && ug.nCells > 0
        && ug.nFaces > 0
        && ug.nTCell - ug.nCells == ug.nBFaces
        && HipProductionFeatureEnabled(
            "ONEFLOW_ENABLE_UNS_HIP_STATE_UPDATE" )
        && HipProductionFeatureEnabled(
            "ONEFLOW_ENABLE_UNS_HIP_BOUNDARY" );
#endif
}

void CalcHipLocalInviscidTimeStep()
{
#ifdef ONEFLOW_ENABLE_HIP
    UnsGrid * grid = Zone::GetUnsGrid();
    CellTimeStepView view;
    view.nCells = ug.nCells;
    view.nGhostCells = ug.nTCell - ug.nCells;
    view.nFaces = ug.nFaces;
    view.nBoundaryFaces = ug.nBFaces;
    view.nEquations = nscom.nEqu;
    view.xNormal = ug.xfn->data();
    view.yNormal = ug.yfn->data();
    view.zNormal = ug.zfn->data();
    view.meshVelocityNormal = ug.vfn->data();
    view.faceArea = ug.farea->data();
    view.cellVolume = ug.cvol->data();
    view.leftCell = ug.lcf->data();
    view.rightCell = ug.rcf->data();
    view.inviscidSpectrum = ( * unsf.invsr )[ 0 ].data();
    view.timeStep = ( * unsf.timestep )[ 0 ].data();
    view.gamma = nscom.gama_ref;
    view.cfl = Iteration::cfl;
    view.maxTimeRatio = nscom.max_time_ratio;
    view.cacheKey = grid;
    view.preferResidentState = true;
    view.downloadToHost = false;
    for ( int equation = 0; equation < view.nEquations; ++ equation )
        view.q[ equation ] = ( * unsf.q )[ equation ].data();
    HipFluxBackend::Shared().CalcLocalInviscidTimeStep( view );
#else
    throw std::runtime_error(
        "HIP local timestep was requested without HIP support" );
#endif
}

// B.5: per-cell local time-step spectra for the viscous LU-SGS flagship
// task path.  The legacy device entry above only covers the inviscid
// MULTI_STAGE resident chain; the flagship pays the serial host face loops
// (calc_time_step was 151 ms/step at 8 zones, the largest single HIP-side
// host stage after the sweep port).  One device thread per owned cell
// reproduces the host's serial deposit order (ascending face id per cell),
// so the outputs agree bit for bit.
bool HipFlagshipSpectrumRequested()
{
    return HipProductionFeatureEnabled(
        "ONEFLOW_ENABLE_UNS_HIP_TIME_STEP_LUSGS" );
}

bool HipFlagshipSpectrumSupported()
{
#ifndef ONEFLOW_ENABLE_HIP
    return false;
#else
    AccelRuntime & runtime = AccelRuntime::Instance();
    return runtime.IsInitialized()
        && runtime.Backend().Kind() == AccelBackendKind::HIP
        && SolverState::solverType == NS_SOLVER
        && GridState::gridLevel == 0
        && GridState::nGrids == 1
        && nscom.nEqu == 5
        && nscom.chemModel == 0
        && nscom.nTModel == 1
        && vis_model.vismodel != 0
        && nscom.timestepModel == 0
        && ctrl.idualtime == 0
        && ( nscom.visSRModel == 2 || nscom.visSRModel == 3 )
        && ug.nCells > 0
        && ug.nFaces > 0;
#endif
}

// Cell-face CSR cached by identity, the same contract the LU-SGS sweep and
// the gradient kernels use.
struct TimeStepCsr
{
    std::vector< int > offsets;
    std::vector< int > ids;
    const int * cachedLeft = nullptr;
    const int * cachedRight = nullptr;
    int cachedCells = -1;
    int cachedFaces = -1;
    bool valid = false;
};

TimeStepCsr & TimeStepCsrCache()
{
    static TimeStepCsr cache;
    return cache;
}

// In-place comparison of the device outputs against a rerun of the unchanged
// host walk on the same inputs.  The host result stays the consumed one.
void ReportTimeStepSelfCheck(
    const std::vector< Real > & deviceInvsr,
    const std::vector< Real > & deviceVissr,
    const std::vector< Real > & deviceTimeStep,
    const MRField * invsr,
    const MRField * vissr,
    const MRField * timestep,
    int nCells )
{
    const auto report = [ & ]( const char * name,
        const std::vector< Real > & device, const MRField * hostField )
    {
        long differing = 0;
        Real worstAbs = 0.0;
        Real worstRel = 0.0;
        int worstCell = -1;
        const auto & host = ( * hostField )[ 0 ];
        for ( int cId = 0; cId < nCells; ++ cId )
        {
            const Real hostValue = host[ cId ];
            const Real deviceValue = device[ cId ];
            if ( hostValue == deviceValue ) continue;
            const Real absDiff = std::fabs( hostValue - deviceValue );
            const Real scale =
                std::max( std::fabs( hostValue ), std::fabs( deviceValue ) );
            const Real relative = scale > 0.0 ? absDiff / scale : 0.0;
            if ( relative > 1.0e-12 ) ++ differing;
            if ( relative > worstRel )
            {
                worstRel = relative;
                worstAbs = absDiff;
                worstCell = cId;
            }
        }
        std::cout << std::setprecision( 17 );
        std::cout << "TIMESTEP_SELFCHECK field=" << name
                  << " step=" << Iteration::outerSteps
                  << " rank=" << Parallel::GetPid()
                  << " zid=" << ZoneState::zid
                  << " cells=" << nCells
                  << " differing=" << differing
                  << " worst_abs=" << worstAbs
                  << " worst_rel=" << worstRel
                  << " at_cell=" << worstCell
                  << std::endl;
    };
    report( "invsr", deviceInvsr, invsr );
    report( "vissr", deviceVissr, vissr );
    report( "timestep", deviceTimeStep, timestep );
}

bool CalcHipFlagshipSpectrum(
    bool selfCheck,
    std::vector< Real > & snapInvsr,
    std::vector< Real > & snapVissr )
{
#ifdef ONEFLOW_ENABLE_HIP
    UnsGrid * grid = Zone::GetUnsGrid();
    if ( grid == nullptr ) return false;
    if ( unsf.q == nullptr || unsf.gama == nullptr
         || unsf.visl == nullptr || unsf.vist == nullptr
         || unsf.invsr == nullptr || unsf.vissr == nullptr
         || unsf.timestep == nullptr
         || ug.lcf == nullptr || ug.rcf == nullptr || ug.xfn == nullptr
         || ug.yfn == nullptr || ug.zfn == nullptr || ug.vfn == nullptr
         || ug.farea == nullptr || ug.xcc == nullptr || ug.ycc == nullptr
         || ug.zcc == nullptr || ug.cvol == nullptr )
    {
        return false;
    }

    const int nCells = ug.nCells;
    const int nFaces = ug.nFaces;
    if ( nCells <= 0 || nFaces <= 0 ) return false;
    const int * leftCell = ug.lcf->data();
    const int * rightCell = ug.rcf->data();

    TimeStepCsr & csr = TimeStepCsrCache();
    if ( ! csr.valid
         || csr.cachedLeft != leftCell
         || csr.cachedRight != rightCell
         || csr.cachedCells != nCells
         || csr.cachedFaces != nFaces )
    {
        BuildCellFaceCsr(
            leftCell, rightCell, nCells, nFaces, ug.nBFaces,
            csr.offsets, csr.ids );
        csr.cachedLeft = leftCell;
        csr.cachedRight = rightCell;
        csr.cachedCells = nCells;
        csr.cachedFaces = nFaces;
        csr.valid = true;
    }

    TimeStepSpectrumView view;
    view.nCells = nCells;
    view.nFaces = nFaces;
    view.nGhostCells = ug.nTCell - nCells;
    view.nEquations = nscom.nEqu;
    view.cellFaceOffsets = csr.offsets.data();
    view.cellFaceIds = csr.ids.data();
    view.leftCell = leftCell;
    view.rightCell = rightCell;
    for ( int equation = 0; equation < 5; ++ equation )
    {
        view.q[ equation ] = ( * unsf.q )[ equation ].data();
    }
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
    view.inviscidSpectrum = ( * unsf.invsr )[ 0 ].data();
    view.viscousSpectrum = ( * unsf.vissr )[ 0 ].data();
    view.timeStep = ( * unsf.timestep )[ 0 ].data();
    view.viscous = vis_model.vismodel != 0;
    view.viscousTimeStepEnabled = nscom.visTimeStepModel > 0;
    view.viscousSpectrumModel = nscom.visSRModel;
    view.reynolds = nscom.reynolds;
    view.cfl = Iteration::cfl;
    view.cacheKey = grid;

    HipFluxBackend::Shared().CalcTimeStepSpectrum( view );

    // In selfcheck mode snapshot the spectra now; the caller reruns the host
    // walk, which recomputes all three fields from the unchanged inputs.
    if ( selfCheck )
    {
        snapInvsr.assign(
            ( * unsf.invsr )[ 0 ].begin(),
            ( * unsf.invsr )[ 0 ].begin() + nCells );
        snapVissr.assign(
            ( * unsf.vissr )[ 0 ].begin(),
            ( * unsf.vissr )[ 0 ].begin() + nCells );
    }
    return true;
#else
    ( void ) selfCheck;
    ( void ) snapInvsr;
    ( void ) snapVissr;
    return false;
#endif
}

}

// Bind mean-flow (NS) pointers on global unsf for time-step kernels.
// Always pins NS_SOLVER (same contract as UNsField::Init).
void BindUNsFieldPointers()
{
    UnsGrid * grid = Zone::GetUnsGrid();
    unsf.invsr = ONEFLOW::GetFieldPointer< MRField >( grid, "invsr" );
    unsf.vissr = ONEFLOW::GetFieldPointer< MRField >( grid, "vissr" );
    unsf.gama  = ONEFLOW::GetFieldPointer< MRField >( grid, ZoneSharedFieldNames::Gamma );
    unsf.q  = FieldHome::GetSolutionField( grid, NS_SOLVER );
    unsf.q1 = FieldHome::GetStageSolutionField( grid, NS_SOLVER, 0 );
    unsf.q2 = FieldHome::GetStageSolutionField( grid, NS_SOLVER, 1 );
    // Update-delta database field; MULTI_STAGE may alias dq to residual in UNsCom::Init.
    unsf.dq = FieldHome::GetUpdateDeltaField( grid, NS_SOLVER );
    unsf.dqdx = FieldHome::GetGradField( grid, NS_SOLVER, 1 );
    unsf.dqdy = FieldHome::GetGradField( grid, NS_SOLVER, 2 );
    unsf.dqdz = FieldHome::GetGradField( grid, NS_SOLVER, 3 );

    // Shared zone physics fields (not solver-prefixed).
    unsf.visl = ONEFLOW::GetFieldPointer< MRField >( grid, ZoneSharedFieldNames::ViscosityLaminar );
    unsf.vist = ONEFLOW::GetFieldPointer< MRField >( grid, ZoneSharedFieldNames::ViscosityTurbulent );
    unsf.res = FieldHome::GetResidualField( grid, NS_SOLVER );
    unsf.res1 = FieldHome::GetStageResidualField( grid, NS_SOLVER, 0 );
    unsf.res2 = FieldHome::GetStageResidualField( grid, NS_SOLVER, 1 );
}

void InitTimeStepUns()
{
    UnsGrid * grid = Zone::GetUnsGrid();

    BindUNsFieldPointers();

    FaceTopo & faceTopo = grid->GetFaceTopo();
    ug.lcf = & faceTopo.GetLeftCells();
    ug.rcf = & faceTopo.GetRightCells();

    FaceMesh & faceMesh = grid->GetFaceMesh();
    CellMesh & cellMesh = grid->GetCellMesh();

    ug.xfn = & faceMesh.xfn;
    ug.yfn = & faceMesh.yfn;
    ug.zfn = & faceMesh.zfn;
    ug.vfn = & faceMesh.vfn;
    ug.farea = & faceMesh.area;

    ug.vfx = & faceMesh.vfx;
    ug.vfy = & faceMesh.vfy;
    ug.vfz = & faceMesh.vfz;

    ug.xfc = & faceMesh.xfc;
    ug.yfc = & faceMesh.yfc;
    ug.zfc = & faceMesh.zfc;

    ug.xcc = & cellMesh.xcc;
    ug.ycc = & cellMesh.ycc;
    ug.zcc = & cellMesh.zcc;

    ug.cvol  = & cellMesh.vol;
    ug.cvol1 = & cellMesh.vol;
    ug.cvol2 = & cellMesh.vol;
    nscom.Init();
}

UTimeStep::UTimeStep()
{
    ;
}

UTimeStep::~UTimeStep()
{
    ;
}

void UTimeStep::Init()
{
    ug.Init();
    unsf.Init();
}

void UTimeStep::CalcTimeStep()
{
    this->Init();

    this->CalcCfl();

    const bool explicitRequest =
        HipProductionFeatureExplicitlyEnabled(
            "ONEFLOW_ENABLE_UNS_HIP_TIME_STEP" );
    bool useHipTimeStep = HipTimeStepRequested();
    if ( useHipTimeStep && ! HipTimeStepSupported() )
    {
        if ( explicitRequest )
        {
            throw std::runtime_error(
                "ONEFLOW_ENABLE_UNS_HIP_TIME_STEP=1 is unsupported for the "
                "current solver, timestep model, or accelerator chain" );
        }
        useHipTimeStep = false;
    }
    if ( useHipTimeStep )
    {
        CalcHipLocalInviscidTimeStep();
        return;
    }

    // B.5: the viscous LU-SGS flagship spectrum + local time step.  A
    // production-policy entry (on with backend=HIP since 2026-12-31; an
    // explicit ONEFLOW_ENABLE_UNS_HIP_TIME_STEP_LUSGS=0 restores the host
    // face loops).  Unsupported configurations fall back to the host.
    bool useHipFlagshipSpectrum = HipFlagshipSpectrumRequested();
    if ( useHipFlagshipSpectrum && ! HipFlagshipSpectrumSupported() )
    {
        useHipFlagshipSpectrum = false;
    }
    if ( useHipFlagshipSpectrum )
    {
        const char * selfCheckEnv =
            std::getenv( "ONEFLOW_TIME_STEP_SELFCHECK" );
        const bool selfCheck =
            selfCheckEnv != nullptr && selfCheckEnv[ 0 ] != '0';
        std::vector< Real > snapInvsr;
        std::vector< Real > snapVissr;
        if ( ! CalcHipFlagshipSpectrum(
                 selfCheck, snapInvsr, snapVissr ) )
        {
            useHipFlagshipSpectrum = false;
        }
        else
        {
            // The min/cap pass stays on the host: serial scan, and the
            // LU-SGS spectrum chain consumes the host fields anyway.
            this->ModifyTimeStep();
            if ( selfCheck )
            {
                std::vector< Real > snapTimeStep(
                    ( * unsf.timestep )[ 0 ].begin(),
                    ( * unsf.timestep )[ 0 ].begin() + ug.nCells );
                // The unchanged host walk; its result stays the consumed one.
                this->CalcSpectrumField();
                this->CalcLocalTimeStep();
                ReportTimeStepSelfCheck(
                    snapInvsr, snapVissr, snapTimeStep,
                    unsf.invsr, unsf.vissr, unsf.timestep, ug.nCells );
            }
            return;
        }
    }

    this->CalcSpectrumField();

    if ( nscom.timestepModel == 0 )
    {
        this->CalcLocalTimeStep();
    }
    else if ( nscom.timestepModel == 1 )
    {
        this->CalcGlobalTimeStep();
    }
    else
    {
        this->CalcLgTimeStep();
    }
}

void UTimeStep::CalcLocalTimeStep()
{
    this->CalcInvTimeStep();

    this->CalcVisTimeStep();

    this->ModifyTimeStep();
}

void UTimeStep::CalcInvTimeStep()
{
    for ( int cId = 0; cId < ug.nCells; ++ cId )
    {
        ug.cId  = cId;
        gcom.cvol  = ( * ug.cvol )[ cId ];
        nscom.invsr = ( * unsf.invsr )[ 0 ][ cId ];
        this->CalcCellInvTimeStep();
        ( * unsf.timestep )[ 0 ][ cId ] = nscom.timestep;
    }
}

void UTimeStep::CalcVisTimeStep()
{
    bool flag = vis_model.vismodel > 0 && nscom.visTimeStepModel > 0;
    if ( ! flag ) return;

    for ( int cId = 0; cId < ug.nCells; ++ cId )
    {
        ug.cId  = cId;
        gcom.cvol  = ( * ug.cvol )[ cId ];
        nscom.vissr = ( * unsf.vissr )[ 0 ][ cId ];
        nscom.timestep = ( * unsf.timestep )[ 0 ][ cId ];
        this->CalcCellVisTimeStep();
        ( * unsf.timestep )[ 0 ][ cId ] = nscom.timestep;
    }
}

void UTimeStep::CalcSpectrumField()
{
    this->CalcInvSpectrumField();
    this->CalcVisSpectrumField();
}

void UTimeStep::CalcInvSpectrumField()
{
    Grid & grid = Zone::GetGridReference();

    MRField * invsr = ONEFLOW::GetFieldPointer< MRField >( &grid, "invsr" );

    ONEFLOW::ZeroField( invsr, 1, grid.nCells );

    for ( int iFace = 0; iFace < grid.nFaces; ++ iFace )
    {
        this->SetId( iFace );

        this->PrepareData();

        this->CalcFaceInvSpec();

        this->UpdateInvSpectrumField();
    }
}

void UTimeStep::CalcVisSpectrumField()
{
    Grid & grid = Zone::GetGridReference();

    MRField * vissr = ONEFLOW::GetFieldPointer< MRField >( &grid, "vissr" );

    ONEFLOW::ZeroField( vissr, 1, grid.nCells );

    if ( vis_model.vismodel <= 0 ) return;

    for ( int iFace = 0; iFace < grid.nFaces; ++ iFace )
    {
        this->SetId( iFace );

        this->PrepareVisData();

        this->CalcFaceVisSpec();

        this->UpdateVisSpectrumField();
    }
}

void UTimeStep::SetId( int fId )
{
    ug.fId = fId;
    ug.lc = ( * ug.lcf )[ fId ];
    ug.rc = ( * ug.rcf )[ fId ];
}

void UTimeStep::PrepareData()
{
    gcom.xfn   = ( * ug.xfn   )[ ug.fId ];
    gcom.yfn   = ( * ug.yfn   )[ ug.fId ];
    gcom.zfn   = ( * ug.zfn   )[ ug.fId ];
    gcom.vfn   = ( * ug.vfn   )[ ug.fId ];
    gcom.farea = ( * ug.farea )[ ug.fId ];

    for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
    {
        nscom.q1[ iEqu ] = ( * unsf.q )[ iEqu ][ ug.lc ];
        nscom.q2[ iEqu ] = ( * unsf.q )[ iEqu ][ ug.rc ];
    }

    nscom.gama1 = ( * unsf.gama  )[ 0 ][ ug.lc ];
    nscom.gama2 = ( * unsf.gama  )[ 0 ][ ug.rc ];
    nscom.gama  = half * ( nscom.gama1 + nscom.gama2 );
}

void UTimeStep::PrepareVisData()
{
    gcom.xfn   = ( * ug.xfn   )[ ug.fId ];
    gcom.yfn   = ( * ug.yfn   )[ ug.fId ];
    gcom.zfn   = ( * ug.zfn   )[ ug.fId ];
    gcom.vfn   = ( * ug.vfn   )[ ug.fId ];
    gcom.farea = ( * ug.farea )[ ug.fId ];

    for ( int iEqu = 0; iEqu < nscom.nTEqu; ++ iEqu )
    {
        nscom.q1[ iEqu ] = ( * unsf.q )[ iEqu ][ ug.lc ];
        nscom.q2[ iEqu ] = ( * unsf.q )[ iEqu ][ ug.rc ];
    }

    nscom.gama1 = ( * unsf.gama )[ 0 ][ ug.lc ];
    nscom.gama2 = ( * unsf.gama )[ 0 ][ ug.rc ];

    gcom.cvol1 = ( * ug.cvol )[ ug.lc ];
    gcom.cvol2 = ( * ug.cvol )[ ug.rc ];

    nscom.visl1   = ( * unsf.visl  )[ 0 ][ ug.lc ];
    nscom.visl2   = ( * unsf.visl  )[ 0 ][ ug.rc ];

    nscom.visl = half * ( nscom.visl1 + nscom.visl2 );

    nscom.vist1 = ( * unsf.vist )[ 0 ][ ug.lc ];
    nscom.vist2 = ( * unsf.vist )[ 0 ][ ug.rc ];

    nscom.vist = half * ( nscom.vist1 + nscom.vist2 );

    gcom.xcc1 = ( * ug.xcc )[ ug.lc ];
    gcom.xcc2 = ( * ug.xcc )[ ug.rc ];

    gcom.ycc1 = ( * ug.ycc )[ ug.lc ];
    gcom.ycc2 = ( * ug.ycc )[ ug.rc ];

    gcom.zcc1 = ( * ug.zcc )[ ug.lc ];
    gcom.zcc2 = ( * ug.zcc )[ ug.rc ];
}

void UTimeStep::UpdateInvSpectrumField()
{
    DepositFaceScalarToCells(
        nscom.invsr,
        ( * unsf.invsr )[ 0 ][ ug.lc ],
        ( * unsf.invsr )[ 0 ][ ug.rc ] );
}

void UTimeStep::UpdateVisSpectrumField()
{
    DepositFaceScalarToCells(
        nscom.vissr,
        ( * unsf.vissr )[ 0 ][ ug.lc ],
        ( * unsf.vissr )[ 0 ][ ug.rc ] );
}

void UTimeStep::ModifyTimeStep()
{
    this->CalcMinTimeStep();
    if ( nscom.max_time_ratio <= 0 ) return;

    Real maxPermittedTimeStep = nscom.max_time_ratio * nscom.minTimeStep;
    for ( int cId = 0; cId < ug.nCells; ++ cId )
    {
        ( * unsf.timestep )[ 0 ][ cId ] = MIN( ( * unsf.timestep )[ 0 ][ cId ], maxPermittedTimeStep );
    }
}

void UTimeStep::CalcGlobalTimeStep()
{
    this->SetTimeStep( ctrl.pdt );
}

void UTimeStep::CalcMinTimeStep()
{
    nscom.minTimeStep = LARGE;
    for ( int cId = 0; cId < ug.nCells; ++ cId )
    {
        nscom.minTimeStep = MIN( ( * unsf.timestep )[ 0 ][ cId ], nscom.minTimeStep );
    }
}

void UTimeStep::SetTimeStep( Real timestep )
{
    for ( int cId = 0; cId < ug.nCells; ++ cId )
    {
        ( * unsf.timestep )[ 0 ][ cId ] = timestep;
    }
}

void UTimeStep::CalcLgTimeStep()
{
    this->CalcLocalTimeStep();
    this->SetTimeStep( nscom.minTimeStep );
    ctrl.pdt = nscom.minTimeStep;
}


EndNameSpace
