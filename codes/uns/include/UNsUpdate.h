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


#pragma once
#include "NsUpdate.h"
BeginNameSpace( ONEFLOW )

class UNsUpdate : public NsUpdate
{
public:
    UNsUpdate ();
    ~UNsUpdate();
public:
    void UpdateFlowField( int solverType ) override;
    // The unchanged per-cell host walk (PrepareData / CalcFlowField /
    // UpdateFlowFieldValue).  Shared by the host fallback and the device
    // update selfcheck, which reruns it on the same inputs.
    void HostFlowFieldUpdateLoop();
    // B.5: LU-SGS flow-field update on the device (ONEFLOW_ENABLE_UNS_HIP_UPDATE_LUSGS,
    // a production-policy entry: on with backend=HIP, an explicit =0 restores
    // the host walk).  Returns false when the request
    // is unsupported or a cell tripped the non-physical guard; the caller
    // then runs the host fallback.  In selfcheck mode the host rerun's result
    // stays the consumed one.
    bool UpdateFlowFieldHip();
    void DumpProbeInfo() override;
    void SolutionFix() override;
    void PrepareData();
    void UpdateFlowFieldValue();
    void DumpUpdatedStateTrace();
};

EndNameSpace
