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
typedef  struct TYPE_3__   TYPE_1__ ;

/* Type definitions */
struct TYPE_3__ {float field_1; float field_2; float field_3; } ;

/* Variables and functions */

// FUNCDEF

float DECOMPILED_FUNC(TYPE_1__ *param_1, float param_2, float param_3)
{
    param_1->field_1 = param_3;
    param_1->field_2 = param_1->field_2 + param_3 / (param_1->field_3 + param_3) * (param_2 - param_1->field_2);
    return param_1->field_2;
}