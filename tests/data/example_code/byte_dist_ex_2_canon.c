// DEPS
#define NULL ((void*)0)
typedef unsigned long size_t;  // Customize by platform.
typedef long intptr_t; typedef unsigned long uintptr_t;
typedef long scalar_t__;  // Either arithmetic or pointer type.
/* By default, we understand bool (as a convenience). */
typedef int bool;
#define false 0
#define true 1

/* Forward declarations */
typedef  struct TYPE_5__   TYPE_1__ ;

/* Type definitions */
struct TYPE_5__ {int field_1; double field_2; double field_3; double field_4; double field_5; int /*<<< orphan*/  field_6; } ;
typedef  int /*<<< orphan*/  TYPE_2__ ;

/* Variables and functions */
 int /*<<< orphan*/  FUN_1 (TYPE_1__*) ; 
 int /*<<< orphan*/  FUN_2 (TYPE_1__*,int /*<<< orphan*/ *) ; 

// FUNCDEF

void DECOMPILED_FUNC(TYPE_1__ *param_1,
    TYPE_2__ *param_2,
    double param_3,
    double param_4,
    double param_5,
    double param_6 )
{
param_1->field_1 = 1;
param_1->field_2 = param_3;
param_1->field_3 = param_4;
param_1->field_4 = param_5;
param_1->field_5 = param_6;


FUN_2(param_1,param_2);
FUN_1(param_1);
*param_2 = param_1->field_6;
}