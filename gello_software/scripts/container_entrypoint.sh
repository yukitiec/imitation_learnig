#!/usr/bin/env bash

set -Eeuo pipefail


# =============================================================================
# Constants
# =============================================================================

readonly ROS_SETUP="/opt/ros/humble/setup.bash"
readonly GELLO_ROOT="/gello"
readonly GELLO_WORKSPACE_SETUP="/gello/ros2_ws/install/setup.bash"
readonly DYNAMIXEL_PYTHON_ROOT="/gello/third_party/DynamixelSDK/python"

readonly GELLO_INSTALL_LOG="/tmp/gello_editable_install.log"
readonly DYNAMIXEL_INSTALL_LOG="/tmp/dynamixel_editable_install.log"


# =============================================================================
# Logging and error handling
# =============================================================================

log_info()
{
    printf '[gello-entrypoint] %s\n' "$*"
}


log_warning()
{
    printf '[gello-entrypoint] WARNING: %s\n' "$*" >&2
}


log_error()
{
    printf '[gello-entrypoint] ERROR: %s\n' "$*" >&2
}


handle_error()
{
    local exit_code=$?
    local line_number="${1:-unknown}"

    log_error \
        "Initialization failed at line ${line_number} " \
        "with exit code ${exit_code}."

    exit "${exit_code}"
}


trap 'handle_error "${LINENO}"' ERR


# =============================================================================
# Environment
# =============================================================================

prepend_path()
{
    local variable_name="$1"
    local new_value="$2"
    local current_value="${!variable_name:-}"

    if [[ -z "${current_value}" ]]; then
        printf -v "${variable_name}" \
            '%s' \
            "${new_value}"

        export "${variable_name}"
        return
    fi

    case ":${current_value}:" in
        *":${new_value}:"*)
            ;;
        *)
            printf -v "${variable_name}" \
                '%s:%s' \
                "${new_value}" \
                "${current_value}"

            export "${variable_name}"
            ;;
    esac
}


configure_environment()
{
    prepend_path \
        PYTHONPATH \
        "/gello"

    prepend_path \
        PYTHONPATH \
        "/gello/third_party/oculus_reader"

    prepend_path \
        CMAKE_PREFIX_PATH \
        "/usr/local"

    prepend_path \
        LD_LIBRARY_PATH \
        "/usr/local/lib"

    prepend_path \
        LD_LIBRARY_PATH \
        "/usr/local/lib64"

    prepend_path \
        LD_LIBRARY_PATH \
        "/usr/local/lib/x86_64-linux-gnu"

    prepend_path \
        LD_LIBRARY_PATH \
        "/usr/lib"
}


# =============================================================================
# ROS and ament setup
# =============================================================================

source_ros_setup()
{
    local setup_file="$1"
    local description="$2"
    local source_status=0

    if [[ ! -f "${setup_file}" ]]; then
        log_warning \
            "${description} was not found: ${setup_file}"

        return 1
    fi

    log_info \
        "Sourcing ${description}: ${setup_file}"

    # ROS and ament-generated setup files may read optional variables,
    # including AMENT_TRACE_SETUP_FILES, before defining them. Temporarily
    # disable Bash nounset while sourcing the generated setup file.
    set +u

    # shellcheck disable=SC1090
    source "${setup_file}" || source_status=$?

    set -u

    if (( source_status != 0 )); then
        log_error \
            "Failed to source ${description}: ${setup_file}"

        return "${source_status}"
    fi

    return 0
}


# =============================================================================
# Editable Python package installation
# =============================================================================

install_editable_package()
{
    local package_root="$1"
    local package_name="$2"
    local log_file="$3"

    if [[ ! -d "${package_root}" ]]; then
        log_warning \
            "${package_name} directory does not exist: ${package_root}"

        return 0
    fi

    if [[ ! -f "${package_root}/setup.py" &&
          ! -f "${package_root}/pyproject.toml" ]]
    then
        log_warning \
            "${package_name} has no setup.py or pyproject.toml: " \
            "${package_root}"

        return 0
    fi

    log_info \
        "Installing ${package_name} in editable mode from ${package_root}"

    rm -f "${log_file}"

    if ! python3 -m pip install \
        --disable-pip-version-check \
        --no-cache-dir \
        --editable "${package_root}" \
        >"${log_file}" 2>&1
    then
        log_error \
            "Editable installation failed for ${package_name}."

        if [[ -f "${log_file}" ]]; then
            printf '\n' >&2
            cat "${log_file}" >&2
        fi

        return 1
    fi

    rm -f "${log_file}"

    log_info \
        "${package_name} editable installation is ready."
}


install_gello()
{
    if [[ ! -d "${GELLO_ROOT}" ]]; then
        log_error \
            "The GELLO repository is not mounted at ${GELLO_ROOT}."

        return 1
    fi

    install_editable_package \
        "${GELLO_ROOT}" \
        "GELLO" \
        "${GELLO_INSTALL_LOG}"
}


install_dynamixel_sdk()
{
    install_editable_package \
        "${DYNAMIXEL_PYTHON_ROOT}" \
        "DynamixelSDK" \
        "${DYNAMIXEL_INSTALL_LOG}"
}


# =============================================================================
# Verification
# =============================================================================

verify_python_environment()
{
    if ! python3 -c \
        "from gello.agents.gello_agent import GelloAgent" \
        >/dev/null 2>&1
    then
        log_error \
            "GELLO import verification failed: " \
            "gello.agents.gello_agent could not be imported."

        return 1
    fi

    if ! python3 -c \
        "import dynamixel_sdk" \
        >/dev/null 2>&1
    then
        log_error \
            "DynamixelSDK import verification failed."

        return 1
    fi

    log_info \
        "Python package verification passed."
}


# =============================================================================
# Command execution
# =============================================================================

execute_command()
{
    if (( $# == 0 )); then
        set -- bash
    fi

    log_info \
        "Starting command: $*"

    exec "$@"
}


# =============================================================================
# Main
# =============================================================================

main()
{
    configure_environment

    if ! source_ros_setup \
        "${ROS_SETUP}" \
        "ROS 2 Humble setup"
    then
        log_error \
            "ROS 2 Humble is required but its setup file could not be sourced."

        return 1
    fi

    install_gello
    install_dynamixel_sdk
    verify_python_environment

    # The workspace can legitimately be absent or unbuilt on the first
    # container start. Warn rather than failing so the user can build it.
    source_ros_setup \
        "${GELLO_WORKSPACE_SETUP}" \
        "GELLO ROS 2 workspace setup" ||
        true

    execute_command "$@"
}


main "$@"