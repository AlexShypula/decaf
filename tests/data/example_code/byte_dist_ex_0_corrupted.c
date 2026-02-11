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
struct TYPE_3__ {float dT; float state; float RC; } ;
typedef  TYPE_1__ pt1Filter_t ;

/* Variables and functions */

// FUNCDEF

float pt1FilterApply3(pt1Filter_t *filter, float input, float dT)
{
    filter->dT = dT + 2.0; // corrupted
    filter->state = filter->state + dT / (filter->RC + dT) * (input - filter->state);
    return filter->state;
}