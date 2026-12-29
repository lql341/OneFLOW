/*---------------------------------------------------------------------------*\
    OneFLOW - LargeScale Multiphysics Scientific Simulation Environment
    Copyright (C) 2017-2026 He Xin and the OneFLOW contributors.
-------------------------------------------------------------------------------
License
    This file is part of OneFLOW.

    OneFLOW is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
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
#include "HXDefine.h"
#include <cstddef>
#include <stdexcept>
#include <vector>

BeginNameSpace( ONEFLOW )

// Cell-to-face CSR in ascending face order: the same neighbour order the host
// Gauss-Seidel walk accumulates in.  Every face contributes its left cell;
// an interior face (face id >= nBoundaryFaces) also contributes its right
// cell, while a boundary face's right cell is a ghost and never owned.
inline void BuildCellFaceCsr(
    const int * leftCell,
    const int * rightCell,
    int nCells,
    int nFaces,
    int nBoundaryFaces,
    std::vector< int > & offsets,
    std::vector< int > & ids )
{
    offsets.assign( static_cast< std::size_t >( nCells ) + 1, 0 );
    for ( int face = 0; face < nFaces; ++ face )
    {
        const int left = leftCell[ face ];
        if ( left >= 0 && left < nCells ) ++ offsets[ left + 1 ];
        if ( face >= nBoundaryFaces )
        {
            const int right = rightCell[ face ];
            if ( right >= 0 && right < nCells ) ++ offsets[ right + 1 ];
        }
    }
    for ( int cell = 0; cell < nCells; ++ cell )
        offsets[ cell + 1 ] += offsets[ cell ];

    ids.assign( static_cast< std::size_t >( offsets[ nCells ] ), 0 );
    std::vector< int > cursor( offsets.begin(), offsets.end() - 1 );
    for ( int face = 0; face < nFaces; ++ face )
    {
        const int left = leftCell[ face ];
        if ( left >= 0 && left < nCells )
            ids[ cursor[ left ] ++ ] = face;
        if ( face >= nBoundaryFaces )
        {
            const int right = rightCell[ face ];
            if ( right >= 0 && right < nCells )
                ids[ cursor[ right ] ++ ] = face;
        }
    }
}

// Dependency levels for one sweep direction.
//
// The host sweep is Gauss-Seidel in cell-id order: cell `c` consumes the
// already-updated delta of every neighbour it depends on.  A cell's level is
// one more than the highest level among those dependencies, so all cells on a
// level are mutually independent and launching the levels in order reproduces
// the sequential chain exactly - not approximately.
//
// `lower` selects the direction: a lower sweep depends on neighbours with a
// smaller id, an upper sweep on neighbours with a larger id.  A dependency
// cycle (only possible with a non-monotone ordering, which the face-id-ordered
// host walk does not have) would leave a cell unassigned; the caller treats an
// unassigned cell as an error rather than silently dropping it.
inline void ComputeSweepLevels(
    const std::vector< int > & offsets,
    const std::vector< int > & ids,
    const int * leftCell,
    const int * rightCell,
    int nCells,
    int nBoundaryFaces,
    bool lower,
    std::vector< int > & levelOffset,
    std::vector< int > & levelCells )
{
    ( void ) nBoundaryFaces;
    std::vector< int > level( static_cast< std::size_t >( nCells ), -1 );

    // Relaxation to a fixed point.  Each pass assigns every cell whose
    // dependencies are already assigned; the number of passes is the level
    // count, which for a structured 3D mesh is O(n^(1/3)) * 3 and therefore
    // small.  A cycle would stop making progress, which the final check
    // reports.
    int assigned = 0;
    int currentLevel = 0;
    while ( assigned < nCells )
    {
        int newlyAssigned = 0;
        for ( int cell = 0; cell < nCells; ++ cell )
        {
            if ( level[ cell ] >= 0 ) continue;

            bool ready = true;
            int dependencyLevel = -1;
            for ( int slot = offsets[ cell ]; slot < offsets[ cell + 1 ]; ++ slot )
            {
                const int face = ids[ slot ];
                const int left = leftCell[ face ];
                const bool isLeft = left == cell;
                const int neighbour = isLeft ? rightCell[ face ] : left;

                // The host's CanNotLowerSolve / CanNotUpperSolve filters a face
                // out of the triangle when the other cell is on the wrong side,
                // so only these faces are actual dependencies.
                if ( lower )
                {
                    if ( neighbour > cell ) continue;
                }
                else
                {
                    if ( neighbour < cell ) continue;
                }
                // A boundary face's ghost is not swept: the loop runs over
                // owned cells only, and the boundary condition writes q[ghost],
                // not dq[ghost].  Its delta is therefore constant for the whole
                // sweep, so it contributes a fixed term and imposes no ordering
                // constraint.  The device kernel still reads it, which is why
                // the delta array spans the ghosts; the value there is whatever
                // the host array holds, copied verbatim.
                if ( neighbour >= nCells ) continue;  // constant, not swept
                if ( level[ neighbour ] < 0 )
                {
                    ready = false;
                    break;
                }
                if ( level[ neighbour ] > dependencyLevel )
                    dependencyLevel = level[ neighbour ];
            }
            if ( ! ready ) continue;

            level[ cell ] = dependencyLevel + 1;
            ++ newlyAssigned;
            if ( level[ cell ] > currentLevel ) currentLevel = level[ cell ];
        }
        if ( newlyAssigned == 0 )
        {
            throw std::runtime_error(
                "LU-SGS sweep dependency graph has a cycle" );
        }
        assigned += newlyAssigned;
    }

    const int nLevels = currentLevel + 1;
    levelOffset.assign( static_cast< std::size_t >( nLevels ) + 1, 0 );
    for ( int cell = 0; cell < nCells; ++ cell )
        ++ levelOffset[ level[ cell ] + 1 ];
    for ( int l = 0; l < nLevels; ++ l )
        levelOffset[ l + 1 ] += levelOffset[ l ];

    levelCells.assign( static_cast< std::size_t >( nCells ), 0 );
    std::vector< int > cursor( levelOffset.begin(), levelOffset.end() - 1 );
    for ( int cell = 0; cell < nCells; ++ cell )
        levelCells[ static_cast< std::size_t >( cursor[ level[ cell ] ] ++ ) ] = cell;
}

EndNameSpace
